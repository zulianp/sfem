// contact.backend: ssmgc. The body's contact surface against a rigid obstacle's signed-distance
// grid, solved by SSMGC (shifted-penalty multigrid on the semi-structured hierarchy, SSMGCStep).
// Dynamic with Newmark (contact-stabilised), one rank, a semi-structured mesh (mesh.semistructured_level >= 2) with the
// micro basis; one obstacle grid.
//
//   contact.ssmgc:
//     gap: nodal          nodal or dual_weighted
//     gap_tol             the penetration the step accepts (default 1e-8 of the body's size; float32 1e-6)
//     curvature           the obstacle's curvature in the tangent (needs gap nodal; its default)
//     solver: {...}       SSMGC's own keys, handed over as it reads them

#include "sfem_PlaygroundContact.hpp"

#ifdef SFEM_ENABLE_RYAML

#include "sfem_CaseRead.hpp"
#include "sfem_ContactCommon.hpp"
#include "sfem_ContactConditions.hpp"
#include "sfem_ContactStabilisedNewmarkScheme.hpp"
#include "sfem_Input.hpp"
#include "sfem_NewmarkScheme.hpp"
#include "sfem_SSMGCStep.hpp"
#include "sfem_blas_factory.hpp"
#include "sfem_log.hpp"
#include "sfem_precision.hpp"

#include "smesh_sideset.hpp"

#include <cstdio>

namespace sfem {

    using namespace case_read;

    int build_contact_ssmgc(const ContactBuild &build, ContactSetup *setup) {
        const auto keys = child(build.node, "ssmgc");
        auto       fs   = build.f->space();
        auto       m    = fs->mesh();

        auto newmark = std::dynamic_pointer_cast<NewmarkScheme>(build.scheme);
        if (build.regime != "dynamic" || !newmark) {
            fprintf(stderr, "Playground: the ssmgc contact needs regime dynamic with dynamics.scheme newmark\n");
            return SFEM_FAILURE;
        }
        if (build.consistent_mass) {
            fprintf(stderr, "Playground: contact needs dynamics.mass lumped\n");
            return SFEM_FAILURE;
        }
        if (m->comm()->size() > 1) {
            fprintf(stderr, "Playground: the ssmgc contact runs on one rank\n");
            return SFEM_FAILURE;
        }
        if (!fs->micro_elements()) {
            fprintf(stderr, "Playground: the ssmgc contact needs a semi-structured mesh (mesh.semistructured_level >= 2) with the micro basis\n");
            return SFEM_FAILURE;
        }

        RigidObstacle obstacle;
        if (read_rigid_obstacle(build, false, &obstacle) != SFEM_SUCCESS) return SFEM_FAILURE;

        // SSMGC restricts the contact surface level by level: it takes sidesets.
        const auto which    = read_string(build.node, "nodes", "skin");
        auto       sidesets = which == "skin" ? smesh::skin_sidesets(m) : build.lookup.find(which);
        if (sidesets.empty()) {
            fprintf(stderr, "Playground: contact.nodes is skin or a named sideset\n");
            return SFEM_FAILURE;
        }
        auto conditions = ContactConditions::create(fs, obstacle.sdfs[0], sidesets, build.es);
        if (!conditions) return SFEM_FAILURE;
        if (conditions->n_constrained_dofs() == 0) {
            fprintf(stderr, "Playground: the obstacle has no contact nodes\n");
            return SFEM_FAILURE;
        }
        const auto gap = read_string(keys, "gap", "nodal");
        if (gap != "nodal" && gap != "dual_weighted") {
            fprintf(stderr, "Playground: unknown contact.ssmgc.gap \"%s\" (nodal, dual_weighted)\n", gap.c_str());
            return SFEM_FAILURE;
        }
        const bool nodal = gap == "nodal";
        conditions->set_gap(nodal ? ContactConditions::Gap::NODAL : ContactConditions::Gap::DUAL_WEIGHTED);
        if (log_enabled(LOG_SETUP, LOG_NORMAL)) {
            log_printf(LOG_SETUP, LOG_NORMAL, LOG_SUMMARY, "Contact: %td nodes (ssmgc)", conditions->n_constrained_dofs());
        }

        auto step = SSMGCStep::create(build.f, conditions, newmark, SSMGCStepOptions{});
        if (!step) return SFEM_FAILURE;
        auto contact = step->contact();
        // Plain Newmark carries the obstacle's reaction into the next predictor and chatters.
        setup->scheme = std::make_shared<ContactStabilisedNewmarkScheme>(newmark, contact);

        SSMGCStepOptions options;
        options.atol = build.newton.atol;
        options.rtol = build.newton.rtol;
        // A shifted-penalty solve meets the bound to its penalty's accuracy, not exactly as
        // node_sdf's QP does.
        const real_t extent = build.box.extent();
        options.gap_tol     = read<real_t>(keys, "gap_tol", by_precision<real_t>(1e-8, 1e-6) * extent);
        // The curvature term is the nodal gap's.
        options.curvature = read<bool>(keys, "curvature", nodal);
        if (options.curvature && !nodal) {
            fprintf(stderr, "Playground: contact.ssmgc.curvature needs contact.ssmgc.gap nodal\n");
            return SFEM_FAILURE;
        }
        // SSMGC's own keys, handed over as it reads them. Full precision unless the case asks
        // for mixed: SSMGC's own default is mixed, whose single-precision smoothers leave a
        // penetration above the step's tolerance.
        // SSMGC solves the step's linearisation to the step's tolerances, so a linear step
        // takes one Newton iteration: its atol bounds the penetration (norm_pen, which
        // bounds the largest penetration only to a factor: a tenth of the step's), its rtol
        // the residual against one at least the Newton residual (the Newton rtol). The
        // contact drop needs up to 104 iterations to meet them, past SSMGC's 100.
        char tolerances[128];
        snprintf(tolerances,
                 sizeof(tolerances),
                 "atol: %.17g\nrtol: %.17g\nmax_it: 300\n",
                 (double)(options.gap_tol / 10),
                 (double)build.newton.rtol);
        // Newton re-linearises the obstacle at every iteration (SSMGCStep::solve updates it at
        // the iterate), so SSMGC solves that linearisation and does not re-sample the obstacle
        // between its own iterations: its convergence test would judge a linearisation it has
        // since moved away from.
        std::string text   = std::string("enable_mixed_precision: false\nenable_nl_obstacle: 0\n") + tolerances;
        auto        solver = child(keys, "solver");
        if (solver.readable() && solver.is_map()) {
            for (auto k : solver.children()) {
                text += std::string(k.key().str, k.key().len) + ": " + std::string(k.val().str, k.val().len) + "\n";
            }
        }
        auto input = std::make_shared<YAMLNoIndent>();
        if (input->parse(text) != SFEM_SUCCESS) return SFEM_FAILURE;
        options.input = input;
        step->set_options(options);
        setup->step = step;

        // The obstacle's force per unit of its reaction: 2 beta of it in a Newmark step, the force
        // on a body at rest on the obstacle (ContactStabilisedNewmarkScheme).
        const real_t    scale = 2 * newmark->weight("beta");
        const ptrdiff_t n     = fs->n_dofs();
        auto            blas  = sfem::blas<real_t>(build.es);
        setup->fields.push_back({"gap", [step](const StepRecord &record, real_t *const out) { return step->gap_field(record.x, out); }});
        setup->fields.push_back({"contact_force", [step, blas, n, scale](const StepRecord &record, real_t *const out) {
                                     blas->zeros(n, out);
                                     if (record.step == 0) return SFEM_SUCCESS;
                                     if (step->reaction_field(record.x, out) != SFEM_SUCCESS) return SFEM_FAILURE;
                                     blas->scal(n, scale, out);
                                     return SFEM_SUCCESS;
                                 }});
        setup->probe = [contact, step, n, es = build.es, touch = real_t(1e-6) * extent, scale, comm = m->comm()] {
            return create_contact_probe([contact](real_t *const out) { contact->reaction(out); },
                                        [step] { return step->min_gap(); },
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
