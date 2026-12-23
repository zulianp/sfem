#include "sfem_ElasticityCase.hpp"

#ifdef SFEM_ENABLE_RYAML

#include <climits>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <list>
#include <sstream>

#include "smesh_communicator.hpp"
#include "smesh_path.hpp"

namespace sfem {

    namespace {
        /// Every key a case may hold, as dotted paths; "[]" stands for the items of a list, and a
        /// trailing ".*" hands the whole subtree to the reader that owns it.
        const char *const SCHEMA[] = {
                "execution_space",
                "restart",
                "nccl",
                "mesh.path",
                "mesh.blocks",
                "mesh.box.n",
                "mesh.box.min",
                "mesh.box.max",
                "mesh.reorder",
                "mesh.promote_to_p2",
                "mesh.refine",
                "mesh.basis",
                "mesh.packed",
                "mesh.renumber",
                "mesh.sidesets[].name",
                "mesh.sidesets[].plane.axis",
                "mesh.sidesets[].plane.at",
                "mesh.sidesets[].plane.tol",
                "mesh.sidesets[].plane.block",
                "mesh.sidesets[].plane.center",
                "mesh.sidesets[].plane.radius",
                "mesh.sidesets[].file",
                "material.*",
                "loads.body_force.density",
                "loads.body_force.g",
                "loads.neumann.*",
                "loads.profile.*",
                "dirichlet_conditions.*",
                "constraints[].type",
                "constraints[].sideset",
                "constraints[].axis",
                "constraints[].center",
                "constraints[].angle",
                "constraints[].profile.*",
                "constraints[].release",
                "constraints[].hold_axial",
                "constraints[].control.torque",
                "constraints[].control.tol",
                "constraints[].control.max_it",
                "fields[].name",
                "fields[].file",
                "fields[].values_per_element",
                "fields[].inclusion.a11",
                "fields[].inclusion.radius",
                "fields[].inclusion.center",
                "fields[].profile.*",
                "initial_conditions.displacement.file",
                "initial_conditions.displacement.components",
                "initial_conditions.velocity.file",
                "initial_conditions.velocity.components",
                "initial_conditions.acceleration.file",
                "initial_conditions.acceleration.components",
                "contact.backend",
                "contact.nodes",
                "contact.obstacle.direction",
                "contact.obstacle.sdf.file",
                "contact.obstacle.sdf[].file",
                "contact.obstacle.shape.type",
                "contact.obstacle.shape.plane",
                "contact.obstacle.shape.slope",
                "contact.obstacle.shape.slope_axis",
                "contact.obstacle.shape.step_width",
                "contact.obstacle.shape.step_drop",
                "contact.obstacle.shape.radius",
                "contact.obstacle.shape.center",
                "contact.obstacle.shape.fillet",
                "contact.obstacle.shape.grid_cells",
                "contact.node_sdf.shift",
                "contact.node_sdf.cutoff",
                "contact.node_sdf.gap_tol",
                "contact.node_sdf.curvature",
                "contact.node_sdf.release.*",
                "contact.node_sdf.qp.max_it",
                "contact.node_sdf.qp.rtol",
                "contact.node_sdf.qp.accept_capped",
                "contact.node_sdf.qp.capped_projects",
                "contact.ssmgc.gap",
                "contact.ssmgc.gap_tol",
                "contact.ssmgc.curvature",
                "contact.ssmgc.solver.*",
                "contact.al_self.delta",
                "contact.al_self.tol",
                "contact.al_self.friction",
                "contact.al_self.C_mu",
                "contact.al_self.Gamma",
                "contact.al_self.ccd_fraction",
                "contact.al_self.eps",
                "contact.al_self.kmin",
                "contact.al_self.converge",
                "contact.al_self.tol_rel",
                "contact.al_self.tol_len_rel",
                "contact.al_self.max_outer",
                "contact.al_self.max_newton",
                "contact.al_self.mu_slow",
                "contact.al_self.mu_grow",
                "contact.al_self.mu_stall",
                "contact.al_self.mu_stall_factor",
                "contact.al_self.mu_stall_max",
                "contact.al_self.mu_balance",
                "contact.al_self.mu_balance_min",
                "contact.al_self.pair_growth",
                "contact.al_self.new_pairs",
                "contact.al_self.lookahead.mode",
                "contact.al_self.lookahead.factor",
                "contact.al_self.trust_radius",
                "contact.al_self.trust_adaptive",
                "contact.al_self.check_intersections",
                "contact.al_self.verbose",
                "contact.al_self.ccd.max_depth",
                "contact.al_self.ccd.tol",
                "contact.al_self.ccd.face_face",
                "contact.al_self.ccd.witness",
                "contact.al_self.linear.type",
                "contact.al_self.linear.cg_min_dofs",
                "contact.al_self.linear.rtol",
                "contact.al_self.linear.atol",
                "contact.al_self.linear.max_it",
                "contact.al_self.linear.storage",
                "contact.al_self.linear.fused",
                "regime",
                "time.dt",
                "time.t_end",
                "time.steps",
                "time.max_cutbacks",
                "time.grow_after",
                "time.predictor",
                "time.adaptive",
                "time.error_tol",
                "time.strain_tol",
                "time.dt_min",
                "dynamics.scheme",
                "dynamics.density",
                "dynamics.mass",
                "dynamics.beta",
                "dynamics.gamma",
                "dynamics.max_order",
                "solver.newton.max_it",
                "solver.newton.fixed_iterations",
                "solver.newton.atol",
                "solver.newton.rtol",
                "solver.newton.divergence_factor",
                "solver.newton.merit",
                "solver.newton.tangent_projection",
                "solver.newton.project_below_alpha",
                "solver.newton.verbose",
                "solver.newton.line_search.enabled",
                "solver.newton.line_search.steps",
                "solver.newton.line_search.c1",
                "solver.newton.line_search.batched",
                "solver.newton.line_search.nonmonotone",
                "solver.newton.line_search.rule",
                "solver.newton.line_search.damping",
                "solver.linear.type",
                "solver.linear.format",
                "solver.linear.preconditioner",
                "solver.linear.rtol",
                "solver.linear.atol",
                "solver.linear.max_it",
                "solver.linear.storage_bytes",
                "solver.linear.error_probe",
                "solver.linear.inexact.store",
                "solver.linear.inexact.encoding",
                "solver.linear.inexact.fold",
                "solver.linear.inexact.traversal",
                "solver.linear.inexact.layout",
                "solver.linear.inexact.inertia",
                "solver.linear.sell.encoding",
                "solver.linear.sell.inertia",
                "output.path",
                "output.export_freq",
                "output.export_dt",
                "output.history_csv",
                "output.checkpoint.path",
                "output.checkpoint.every_steps",
                "output.checkpoint.every_seconds",
                "output.checkpoint.keep",
                "output.checkpoint.wall_limit",
                "output.checkpoint.async",
                "output.checkpoint.io",
                "output.history_snapshots.times",
                "output.history_snapshots.path",
                "output.fields",
                "output.quantities",
                "output.probes[].type",
                "output.probes[].name",
                "output.probes[].at",
                "output.probes[].rates",
                "output.probes[].constraint",
                "log.level",
                "log.setup",
                "log.solid",
                "log.contact",
        };

        bool starts_with(const std::string &s, const std::string &prefix) { return s.compare(0, prefix.size(), prefix) == 0; }

        enum class Match { NONE, PREFIX, LEAF, SUBTREE };

        Match match(const std::string &path) {
            Match best = Match::NONE;
            for (const char *const entry : SCHEMA) {
                std::string pattern(entry);
                const bool  subtree = pattern.size() > 2 && pattern.compare(pattern.size() - 2, 2, ".*") == 0;
                if (subtree) {
                    pattern.resize(pattern.size() - 2);
                    if (path == pattern || starts_with(path, pattern + ".") || starts_with(path, pattern + "[]")) {
                        return Match::SUBTREE;
                    }
                }
                if (path == pattern) {
                    best = Match::LEAF;
                } else if (best == Match::NONE && (starts_with(pattern, path + ".") || starts_with(pattern, path + "[]"))) {
                    best = Match::PREFIX;
                }
            }
            return best;
        }

        int validate(const ryml::ConstNodeRef &node, const std::string &path) {
            if (!path.empty()) {
                const Match m = match(path);
                if (m == Match::NONE) {
                    fprintf(stderr, "ElasticityCase: unknown key \"%s\"\n", path.c_str());
                    return SFEM_FAILURE;
                }
                if (m == Match::SUBTREE || m == Match::LEAF) return SFEM_SUCCESS;
            }

            if (node.is_map()) {
                for (auto child : node.children()) {
                    const auto        k   = child.key();
                    const std::string key = std::string(k.str, k.len);
                    if (validate(child, path.empty() ? key : path + "." + key) != SFEM_SUCCESS) return SFEM_FAILURE;
                }
                return SFEM_SUCCESS;
            }

            if (node.is_seq()) {
                for (auto child : node.children()) {
                    if (validate(child, path + "[]") != SFEM_SUCCESS) return SFEM_FAILURE;
                }
                return SFEM_SUCCESS;
            }

            fprintf(stderr, "ElasticityCase: \"%s\" needs a value below it\n", path.c_str());
            return SFEM_FAILURE;
        }

        std::vector<std::string> split(const std::string &s, const char sep) {
            std::vector<std::string> parts;
            std::stringstream        ss(s);
            std::string              part;
            while (std::getline(ss, part, sep)) parts.push_back(part);
            return parts;
        }

        bool is_index(const std::string &s) {
            if (s.empty()) return false;
            for (char c : s) {
                if (c < '0' || c > '9') return false;
            }
            return true;
        }

        /// "a.b.c=value", the value YAML: a scalar, or a flow list or map.
        /// `parsed` keeps the trees the values were parsed into: merge_with refers to their
        /// strings rather than copying them.
        int apply_override(ryml::Tree &tree, std::list<ryml::Tree> &parsed_values, const std::string &assignment) {
            const auto eq = assignment.find('=');
            if (eq == std::string::npos || eq == 0) {
                fprintf(stderr, "ElasticityCase: override \"%s\" is not key=value\n", assignment.c_str());
                return SFEM_FAILURE;
            }

            const std::string path  = assignment.substr(0, eq);
            const std::string value = "v: " + assignment.substr(eq + 1);

            parsed_values.push_back(ryml::parse_in_arena(ryml::to_csubstr(value)));
            ryml::Tree &parsed = parsed_values.back();

            const auto    keys = split(path, '.');
            ryml::id_type node = tree.root_id();
            for (size_t k = 0; k < keys.size(); ++k) {
                const auto &key = keys[k];
                if (tree.is_seq(node)) {
                    if (!is_index(key) || std::stoul(key) >= (size_t)tree.num_children(node)) {
                        fprintf(stderr, "ElasticityCase: override \"%s\": no item %s\n", path.c_str(), key.c_str());
                        return SFEM_FAILURE;
                    }
                    node = tree.child(node, (ryml::id_type)std::stoul(key));
                    continue;
                }

                // A key the path goes on through holds a mapping: a missing one is added as one, a
                // value is replaced by one (a node made a map in place would still be a value).
                const bool    leaf  = k + 1 == keys.size();
                ryml::id_type child = tree.find_child(node, ryml::to_csubstr(key));
                if (child != ryml::NONE && !leaf && !tree.is_container(child)) {
                    const ryml::id_type before = tree.prev_sibling(child);
                    tree.remove(child);
                    child = tree.insert_child(node, before);
                    tree.set_key(child, tree.to_arena(ryml::to_csubstr(key)));
                    tree.set_map(child);
                }
                if (child == ryml::NONE) {
                    child = tree.append_child(node);
                    tree.set_key(child, tree.to_arena(ryml::to_csubstr(key)));
                    if (leaf) {
                        tree.set_val(child, "");
                    } else {
                        tree.set_map(child);
                    }
                }
                node = child;
            }

            // merge_with copies the source's key along with its value; the node keeps its own.
            const bool    keyed = tree.has_key(node);
            const ryml::csubstr key = keyed ? tree.key(node) : ryml::csubstr();
            if (tree.has_children(node)) tree.remove_children(node);
            tree.merge_with(&parsed, parsed["v"].id(), node);
            if (keyed) tree.set_key(node, key);
            return SFEM_SUCCESS;
        }
    }  // namespace

    // The directory relative paths in the case file are read against.
    static std::string case_dir(const std::string &path) {
        const auto slash = path.find_last_of('/');
        return slash == std::string::npos ? std::string(".") : path.substr(0, slash);
    }

    // The file's contents; false, with the reason on stderr, when it cannot be read.
    // A read that stops part way, or throws (an allocation), is a failure too: across ranks rank 0
    // must reach the size's broadcast whatever happened here.
    static bool read_file(const std::string &path, std::string &contents) {
        try {
            std::ifstream is(path);
            if (!is.good()) {
                fprintf(stderr, "ElasticityCase: unable to read %s\n", path.c_str());
                return false;
            }
            std::stringstream ss;
            // An empty file inserts nothing, which would mark the copy failed.
            if (is.peek() != std::ifstream::traits_type::eof()) ss << is.rdbuf();
            if (is.bad() || ss.fail()) {
                fprintf(stderr, "ElasticityCase: %s could not be read whole\n", path.c_str());
                return false;
            }
            contents = ss.str();
            return true;
        } catch (const std::exception &e) {
            fprintf(stderr, "ElasticityCase: reading %s failed: %s\n", path.c_str(), e.what());
            return false;
        }
    }

    std::unique_ptr<ElasticityCase> ElasticityCase::read(const std::string &path, const std::vector<std::string> &overrides) {
        std::string contents;
        if (!read_file(path, contents)) return nullptr;
        return parse(contents, case_dir(path), overrides);
    }

    std::unique_ptr<ElasticityCase> ElasticityCase::read(const std::shared_ptr<smesh::Communicator> &comm,
                                                         const std::string                          &path,
                                                         const std::vector<std::string>             &overrides) {
        if (!comm || comm->size() == 1) return read(path, overrides);

        // Its size first, -1 for a file rank 0 could not read; then the contents.
        std::string contents;
        int64_t     size = -1;
        if (comm->rank() == 0 && read_file(path, contents)) size = (int64_t)contents.size();
        comm->broadcast(&size, 1, 0);
        if (size < 0) return nullptr;
        // One message carries at most INT_MAX bytes; the same size, so the same answer, on every rank.
        if (size > (int64_t)INT_MAX) {
            if (comm->rank() == 0) fprintf(stderr, "ElasticityCase: %s is too large to send (%lld bytes)\n", path.c_str(), (long long)size);
            return nullptr;
        }
        contents.resize(size);
        if (size > 0) comm->broadcast(contents.data(), (int)size, 0);

        return parse(contents, case_dir(path), overrides);
    }

    std::unique_ptr<ElasticityCase> ElasticityCase::parse(const std::string              &yaml,
                                                          const std::string              &base_dir,
                                                          const std::vector<std::string> &overrides) {
        std::unique_ptr<ElasticityCase> ret(new ElasticityCase());
        ret->tree_     = ryml::parse_in_arena(ryml::to_csubstr(yaml));
        ret->base_dir_ = base_dir;

        if (!ret->tree_.rootref().is_map()) {
            if (ret->tree_.rootref().has_children()) {
                fprintf(stderr, "ElasticityCase: the document must be a map\n");
                return nullptr;
            }
            ret->tree_.rootref().set_map();
        }

        for (const auto &o : overrides) {
            if (apply_override(ret->tree_, ret->overrides_, o) != SFEM_SUCCESS) return nullptr;
        }

        if (validate(ret->tree_.crootref(), "") != SFEM_SUCCESS) return nullptr;
        return ret;
    }

    ryml::ConstNodeRef ElasticityCase::root() const { return tree_.crootref(); }
    const std::string &ElasticityCase::base_dir() const { return base_dir_; }

    std::string ElasticityCase::emit() const { return ryml::emitrs_yaml<std::string>(tree_); }

    std::string ElasticityCase::resolve(const std::string &path) const {
        if (path.empty() || path[0] == '/' || base_dir_.empty()) return path;
        return (smesh::Path(base_dir_) / path).to_string();
    }

}  // namespace sfem

#endif  // SFEM_ENABLE_RYAML
