// contact.backend: node_sdf. Each node of the body's contact surface against a rigid obstacle's
// signed-distance grid, in its own frame (NodeObstacleContact); Newton's step solves the bound-
// constrained linearisation with MPRGP (NodeObstacleStep). Steady, quasi-static, or dynamic with
// Newmark (contact-stabilised) or BDF2; any number of ranks.
//
//   contact.node_sdf:
//     shift, cutoff       the obstacle moved along its normal; nodes farther than cutoff ignored
//     release: <profile>  a start inside the obstacle, let out of it as the profile goes 0 to 1
//     gap_tol             the penetration the step accepts (default 1e-10 of the body's size; float32 1e-6)
//     curvature           the obstacle's curvature in the tangent
//     qp: {solver: mprgp | multigrid | nonlinear_multigrid, max_it, rtol, accept_capped, capped_projects}; multigrid's levels:
//     solver.linear.amg

#include "sfem_PlaygroundContact.hpp"

#ifdef SFEM_ENABLE_RYAML

#include "sfem_BDF2Scheme.hpp"
#include "sfem_CaseRead.hpp"
#include "sfem_ContactCommon.hpp"
#include "sfem_ContactStabilisedNewmarkScheme.hpp"
#include "sfem_LoadProfile.hpp"
#include "sfem_NewmarkScheme.hpp"
#include "sfem_NodeObstacleContact.hpp"
#include "sfem_NodeObstacleStep.hpp"
#include "sfem_Obstacle.hpp"
#include "sfem_amg.hpp"
#include "sfem_blas_factory.hpp"
#include "sfem_log.hpp"
#include "sfem_precision.hpp"

#include "smesh_sideset.hpp"

#include <cstdio>

namespace sfem {

    using namespace case_read;

    int build_contact_node_sdf(const ContactBuild &build, ContactSetup *setup) {
        const auto keys = child(build.node, "node_sdf");
        auto       fs   = build.f->space();
        auto       m    = fs->mesh();

        // Under inertia the obstacle takes Newmark, which it stabilises (ContactStabilisedNewmarkScheme),
        // or BDF2, whose velocity is the displacements' and carries no reaction. Its step and its
        // reaction are built on the lumped mass.
        auto newmark = std::dynamic_pointer_cast<NewmarkScheme>(build.scheme);
        auto bdf2    = std::dynamic_pointer_cast<BDF2Scheme>(build.scheme);
        if (build.regime == "dynamic" && !newmark && !bdf2) {
            fprintf(stderr, "Playground: the node_sdf contact needs dynamics.scheme newmark or bdf2 (or regime steady, quasi_static)\n");
            return SFEM_FAILURE;
        }
        if (build.consistent_mass) {
            fprintf(stderr, "Playground: contact needs dynamics.mass lumped\n");
            return SFEM_FAILURE;
        }

        NodeObstacleStepOptions options;
        const auto              qp     = child(keys, "qp");
        const auto              solver = read_string(qp, "solver", "mprgp");
        options.qp_solver              = solver == "multigrid"             ? ObstacleQP::MULTIGRID
                                         : solver == "nonlinear_multigrid" ? ObstacleQP::CYCLE
                                                                           : ObstacleQP::MPRGP;
        if (options.qp_solver == ObstacleQP::MPRGP && solver != "mprgp") {
            fprintf(stderr,
                    "contact.node_sdf.qp.solver: %s is neither mprgp, multigrid nor nonlinear_multigrid\n",
                    solver.c_str());
            return SFEM_FAILURE;
        }
        // Beside the obstacle's distances, which take longer.
        if (options.qp_solver != ObstacleQP::MPRGP) prepare_amg(build.es);

        RigidObstacle obstacle;
        if (read_rigid_obstacle(build, true, &obstacle) != SFEM_SUCCESS) return SFEM_FAILURE;

        // Every node of the body's surface by default: a free body can touch with any face.
        const auto          which = read_string(build.node, "nodes", "skin");
        SharedBuffer<idx_t> nodes;
        if (which == "skin") {
            nodes = smesh::create_nodeset_from_sidesets(m, smesh::skin_sidesets(m));
        } else {
            auto sidesets = build.lookup.find(which);
            if (sidesets.empty() || build.packed_renumbered) {
                fprintf(stderr, "Playground: contact.nodes is skin or a named sideset of an unpacked or unrenumbered mesh\n");
                return SFEM_FAILURE;
            }
            nodes = smesh::create_nodeset_from_sidesets(m, sidesets);
        }
        if (m->comm()->size() > 1) {
            // Each node by the rank that owns it: the others' copies are not constrained twice.
            const ptrdiff_t    owned_nodes = fs->n_dofs_owned() / fs->block_size();
            std::vector<idx_t> owned;
            for (ptrdiff_t i = 0; i < (ptrdiff_t)nodes->size(); ++i) {
                if (nodes->data()[i] < owned_nodes) owned.push_back(nodes->data()[i]);
            }
            nodes = create_host_buffer<idx_t>(owned.size());
            std::copy(owned.begin(), owned.end(), nodes->data());
        }
        auto contact = std::make_shared<NodeObstacleContact>(
                obstacle.sdfs, m->comm(), nodes, m->points(), fs->n_dofs(), fs->n_dofs_owned(), obstacle.direction, build.es);
        // Over every rank: a rank may own none of the surface's nodes (many ranks, a thin body),
        // and returning on that rank alone leaves the others waiting in the solve's collectives.
        const ptrdiff_t n_contact = m->comm()->size() > 1 ? m->comm()->sum(contact->size()) : contact->size();
        if (n_contact == 0) {
            if (m->comm()->rank() == 0) fprintf(stderr, "Playground: the obstacle has no contact nodes\n");
            return SFEM_FAILURE;
        }
        contact->set_shift(read<real_t>(keys, "shift", 0));
        contact->set_cutoff(read<real_t>(keys, "cutoff", real_t(obstacle_unreachable)));
        if (has(keys, "release")) {
            // A start inside the obstacle, let out of it as the profile goes from 0 to 1: the
            // penetration of the start is captured once it is set (a restart has the penetration
            // still to release in its checkpoint, NodeObstacleStep).
            LoadProfile release;
            if (LoadProfile::from_yaml(keys["release"], release, build.config.base_dir()) != SFEM_SUCCESS) return SFEM_FAILURE;
            contact->set_release(release.value(0));
            setup->time_dependent.push_back([contact, release](const real_t t) {
                contact->set_release(release.value(t));
                return SFEM_SUCCESS;
            });
            setup->start = [contact](const real_t *const x) {
                contact->capture_penetration(x);
                return SFEM_SUCCESS;
            };
        }
        if (m->comm()->rank() == 0 && log_enabled(LOG_SETUP, LOG_NORMAL)) {
            log_printf(LOG_SETUP, LOG_NORMAL, LOG_SUMMARY, "Contact: %td nodes", n_contact);
        }

        // Plain Newmark carries the obstacle's reaction into the next predictor and chatters.
        setup->scheme = newmark ? std::make_shared<ContactStabilisedNewmarkScheme>(newmark, contact) : build.scheme;

        options.atol = build.newton.atol;
        options.rtol = build.newton.rtol;
        // Contact is resolved to this fraction of the body's size, or to gap_tol (a length).
        const real_t extent = build.box.extent();
        options.gap_tol     = read<real_t>(keys, "gap_tol", by_precision<real_t>(1e-10, 1e-6) * extent);
        options.qp_max_it   = read<int>(qp, "max_it", options.qp_max_it);
        options.qp_rtol     = read<real_t>(qp, "rtol", options.qp_rtol);
        options.amg         = build.linear.amg;
        options.qp_accept_capped   = read<bool>(qp, "accept_capped", options.qp_accept_capped);
        options.qp_capped_projects = read<bool>(qp, "capped_projects", options.qp_capped_projects);
        if (options.qp_capped_projects && build.newton.tangent_projection != TangentProjection::ON_FAILURE &&
            m->comm()->rank() == 0 && log_enabled(LOG_SETUP, LOG_NORMAL)) {
            log_printf(LOG_SETUP,
                       LOG_NORMAL,
                       LOG_SUMMARY,
                       "Playground: contact.node_sdf.qp.capped_projects is ignored without solver.newton.tangent_projection: on_failure");
        }
        options.curvature = read<bool>(keys, "curvature", options.curvature);
        // The step's tangent, in the format an unconstrained step's would take.
        options.tangent.format        = build.linear.format;
        options.tangent.inexact       = build.linear.inexact;
        options.tangent.sell_encoding = build.linear.sell_encoding;
        options.tangent.sell_inertia  = build.linear.sell_inertia;
        options.tangent.storage_bytes = build.linear.storage_bytes;
        setup->step                   = NodeObstacleStep::create(build.f, contact, setup->scheme, options);
        if (!setup->step) return SFEM_FAILURE;

        // The obstacle's force per unit of its reaction: in a Newmark step 2 beta of it, the force
        // on a body at rest on the obstacle (ContactStabilisedNewmarkScheme), half for the
        // trapezoidal rule; in a BDF2 or a static step the reaction.
        const real_t    scale = newmark ? 2 * newmark->weight("beta") : real_t(1);
        const ptrdiff_t n     = fs->n_dofs();
        auto            blas  = sfem::blas<real_t>(build.es);
        setup->fields.push_back({"gap", [contact](const StepRecord &record, real_t *const out) {
                                     contact->update(record.x);
                                     contact->gap_field(out);
                                     return SFEM_SUCCESS;
                                 }});
        setup->fields.push_back({"contact_force", [contact, blas, n, scale](const StepRecord &record, real_t *const out) {
                                     blas->zeros(n, out);
                                     if (record.step == 0) return SFEM_SUCCESS;
                                     contact->reaction(out);
                                     blas->scal(n, scale, out);
                                     return SFEM_SUCCESS;
                                 }});
        setup->probe = [contact, n, es = build.es, touch = real_t(1e-6) * extent, scale, comm = m->comm()] {
            return create_contact_probe([contact](real_t *const out) { contact->reaction(out); },
                                        [contact] { return contact->min_gap(); },
                                        n,
                                        es,
                                        touch,
                                        scale,
                                        comm);
        };
        setup->write_geometry = [obstacle, comm = m->comm()](const smesh::Path &path) { obstacle.write(comm, path); };
        return SFEM_SUCCESS;
    }

}  // namespace sfem

#endif  // SFEM_ENABLE_RYAML
