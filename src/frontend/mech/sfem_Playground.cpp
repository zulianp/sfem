#include "sfem_Playground.hpp"
#include "sfem_rotation_blend_kernels.hpp"
#ifdef SFEM_ENABLE_CUDA
#include "sfem_RotationBlend_cuda.hpp"
#endif
#include "sfem_log.hpp"

#include <map>

#include "sfem_Checkpoint.hpp"

#ifdef SFEM_ENABLE_RYAML

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <list>
#include <sstream>
#include <string>
#include <vector>

#include "sfem_blas_factory.hpp"
#include "smesh_glob.hpp"
#ifdef SFEM_ENABLE_CUDA
#include "sfem_Function_incore_cuda.hpp"
#endif
#include "sfem_BDF2Scheme.hpp"
#include "sfem_BackwardEulerScheme.hpp"
#include "sfem_Function.hpp"
#include "sfem_HistoryDependent.hpp"
#include "sfem_NewmarkScheme.hpp"
#include "sfem_Input.hpp"
#include "sfem_CaseRead.hpp"
#include "sfem_PlaygroundContact.hpp"
#include "sfem_MemoryLedger.hpp"
#include "sfem_MultistepStrainRate.hpp"
#include "sfem_Observers.hpp"
#include "sfem_RelaxationGroups.hpp"
#include "sfem_Rotation.hpp"
#include "sfem_StateField.hpp"
#include "sfem_TorqueControl.hpp"
#include "sfem_UnconstrainedStep.hpp"
#include "smesh_mesh_reorder.hpp"
#include "smesh_sideset.hpp"

namespace sfem {

#ifdef SFEM_ENABLE_CUDA
    std::shared_ptr<Op> to_device(const std::shared_ptr<NeumannConditions> &nc);
#endif

    using namespace case_read;

    namespace {
        /// The case's `log` block: `level` for every component, then each component's own
        /// (sfem_log.hpp): `log: {level: normal, solid: verbose, contact: debug}`.
        int read_log_levels(const ryml::ConstNodeRef &root) {
            const auto node = child(root, "log");
            if (!node.readable()) return SFEM_SUCCESS;
            if (has(node, "level")) {
                const auto name  = read_string(node, "level", "normal");
                const int  level = log_level_from_name(name.c_str());
                if (level < 0) {
                    fprintf(stderr, "Playground: unknown log.level \"%s\" (quiet, normal, verbose, debug)\n", name.c_str());
                    return SFEM_FAILURE;
                }
                set_log_levels(level);
            }
            for (int c = 0; c < LOG_COMPONENTS; c++) {
                const char *key = log_component_name(c);
                if (!has(node, key)) continue;
                const auto name  = read_string(node, key, "normal");
                const int  level = log_level_from_name(name.c_str());
                if (level < 0) {
                    fprintf(stderr, "Playground: unknown log.%s \"%s\" (quiet, normal, verbose, debug)\n", key, name.c_str());
                    return SFEM_FAILURE;
                }
                set_log_level(c, level);
            }
            return SFEM_SUCCESS;
        }

        /// The active strain of a spherical inclusion, per element: diag(a11, 1, 1) / det inside the
        /// ball, the identity outside, 9 entries per element, row-major.
        void fill_inclusion(const std::shared_ptr<Mesh> &mesh,
                            const real_t                 center[3],
                            const real_t                 radius,
                            const real_t                 a11,
                            real_t *const                Fa) {
            const ptrdiff_t nelements = mesh->n_elements();
            const int       nxe       = mesh->n_nodes_per_element(0);
            auto            elements  = mesh->elements(0)->data();
            auto            points    = mesh->points()->data();
            const real_t    r2        = radius * radius;

#pragma omp parallel for
            for (ptrdiff_t e = 0; e < nelements; ++e) {
                real_t c[3] = {0, 0, 0};
                for (int v = 0; v < nxe; ++v) {
                    for (int d = 0; d < 3; ++d) c[d] += points[d][elements[v][e]];
                }
                real_t d2 = 0;
                for (int d = 0; d < 3; ++d) {
                    const real_t dc = c[d] / nxe - center[d];
                    d2 += dc * dc;
                }
                const real_t a = d2 <= r2 ? a11 : real_t(1);
                real_t *const F = &Fa[9 * e];
                for (int k = 0; k < 9; ++k) F[k] = 0;
                // diag(a, 1, 1) divided by its determinant a.
                F[0] = 1;
                F[4] = 1 / a;
                F[8] = 1 / a;
            }
        }

        /// Whether any condition of the list has a load profile.
        [[maybe_unused]] bool has_profile(const ryml::ConstNodeRef &conditions) {
            for (auto c : conditions.children()) {
                if (c.is_map() && c.has_child("profile")) return true;
            }
            return false;
        }

        struct Box {
            real_t lo[3]{0, 0, 0};
            real_t hi[3]{0, 0, 0};
        };

        /// The mesh's bounding box, reduced across the threads. smesh's
        /// Mesh::compute_bounding_box updates one shared min and max from every thread of a
        /// parallel loop; at 72 threads it returns a different box from run to run (a hemisphere
        /// centred at x = 0.75 instead of 1, its radius 0.1875 instead of 0.25).
        Box bounding_box(const std::shared_ptr<Mesh> &mesh) {
            const int            dim    = mesh->spatial_dimension();
            const geom_t *const *points = mesh->points()->data();
            const ptrdiff_t      n      = mesh->n_nodes();
            Box                  box;
            for (int d = 0; d < dim; ++d) {
                real_t lo = points[d][0], hi = points[d][0];
#pragma omp parallel for reduction(min : lo) reduction(max : hi)
                for (ptrdiff_t i = 0; i < n; ++i) {
                    lo = std::min(lo, (real_t)points[d][i]);
                    hi = std::max(hi, (real_t)points[d][i]);
                }
                // Over the ranks: every rank's box is the same, the mesh's.
                box.lo[d] = mesh->comm()->size() > 1 ? -mesh->comm()->max(-lo) : lo;
                box.hi[d] = mesh->comm()->size() > 1 ? mesh->comm()->max(hi) : hi;
            }
            return box;
        }

    }  // namespace

    namespace {
        // SIGTERM (a job's time limit, scancel): the run writes a checkpoint at its next committed
        // step and stops (CheckpointWriter).
        volatile std::sig_atomic_t terminate_requested = 0;
        extern "C" void            request_terminate(int) { terminate_requested = 1; }
    }  // namespace

    class Playground::Impl {
    public:
        ExecutionSpace                                     es{EXECUTION_SPACE_HOST};
        std::shared_ptr<Mesh>                              mesh;
        std::shared_ptr<FunctionSpace>                     fs;
        std::shared_ptr<Function>                          f;
        std::shared_ptr<Op>                                material;
        std::shared_ptr<TimeScheme>                        scheme;
        std::shared_ptr<NewtonSolver>                      newton;
        std::shared_ptr<NonlinearSolver>                   nonlinear;
        std::unique_ptr<Stepper>                           stepper;
        SharedBuffer<real_t>                               x;
        /// restart: the checkpoint the run goes on from (a checkpoint file, or a folder of them),
        /// read after the initial conditions and the observers.
        std::shared_ptr<Checkpoint>                        restart;
        /// output.checkpoint: when the run writes its checkpoints; none without.
        bool                                               checkpointing{false};
        bool                                               restarted{false};
        CheckpointOptions                                  checkpoint_options;
        SidesetLookup                                      lookup;
        bool                                               verbose{true};
        bool                                               packed{true};
        bool                                               renumber{true};
        // mesh.promote_to_p2: the promoted mesh has no file ids (node_mapping) for its nodes.
        bool                                               promoted{false};
        FunctionSpace::SemiStructuredBasis                 basis{FunctionSpace::SemiStructuredBasis::MICRO};
        std::shared_ptr<DirichletConditions>               host_dirichlet;
        std::vector<std::pair<std::shared_ptr<Constraint>, real_t>> releases;
        std::vector<std::shared_ptr<Rotation>>             rotations;
        std::shared_ptr<Rotation>                          torque_controlled;
        TorqueControlOptions                               torque_control;
        std::list<ryml::Tree>                              documents;
        /// contact: what its backend plugs in (sfem_PlaygroundContact.hpp).
        bool                                               has_contact{false};
        ContactSetup                                       contact;
        bool                                               consistent_mass{false};
        NewtonOptions                                      newton_options;
        LinearSolverOptions                                linear;
        std::shared_ptr<NewmarkScheme>                     newmark;

        int build_mesh(const std::shared_ptr<Communicator> &comm, const ElasticityCase &config) {
            auto node = child(config.root(), "mesh");
            const auto blocks = read_list<std::string>(node, "blocks", {});
            if (has(node, "path")) {
                mesh = Mesh::create_from_file(comm, smesh::Path(config.resolve(read_string(node, "path", ""))), blocks);
            } else if (!blocks.empty()) {
                fprintf(stderr, "Playground: mesh.blocks selects blocks of a mesh read from a path\n");
                return SFEM_FAILURE;
            } else if (has(node, "box")) {
                auto box = node["box"];
                auto n   = read_list<ptrdiff_t>(box, "n", {1, 1, 1});
                auto lo  = read_list<real_t>(box, "min", {0, 0, 0});
                auto hi  = read_list<real_t>(box, "max", {1, 1, 1});
                if (n.size() != 3 || lo.size() != 3 || hi.size() != 3) {
                    fprintf(stderr, "Playground: mesh.box needs three entries in n, min and max\n");
                    return SFEM_FAILURE;
                }
                mesh = Mesh::create_hex8_cube(comm, n[0], n[1], n[2], lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]);
            } else {
                fprintf(stderr, "Playground: mesh needs a path or a box\n");
                return SFEM_FAILURE;
            }
            if (!mesh) return SFEM_FAILURE;

            const auto reorder = read_string(node, "reorder", "none");
            if (reorder != "none") {
                // Sidesets and nodesets read from files name the numbering on disk: reorder only
                // meshes whose sets are given by selectors here.
                smesh::SFC sfc(reorder);
                if (sfc.reorder(*mesh) != SFEM_SUCCESS) return SFEM_FAILURE;
            }
            const int refine = read<int>(node, "refine", 0);
            if (comm->size() > 1 && (refine > 0 || read<bool>(node, "promote_to_p2", false))) {
                fprintf(stderr, "Playground: mesh.refine and mesh.promote_to_p2 run on one rank\n");
                return SFEM_FAILURE;
            }
            if (read<bool>(node, "promote_to_p2", false)) {
                if (refine > 0) {
                    fprintf(stderr, "Playground: mesh.promote_to_p2 and mesh.refine exclude each other\n");
                    return SFEM_FAILURE;
                }
                mesh     = smesh::promote_to(smesh::TET10, mesh);
                promoted = true;
            } else if (refine > 0) {
                mesh = smesh::to_semistructured(refine, mesh, true, false);
            }
            packed   = read<bool>(node, "packed", true);
            renumber = read<bool>(node, "renumber", true);
            const auto basis_name = read_string(node, "basis", "micro");
            if (basis_name != "micro" && basis_name != "high_order") {
                fprintf(stderr, "Playground: unknown mesh.basis \"%s\" (micro or high_order)\n", basis_name.c_str());
                return SFEM_FAILURE;
            }
            basis = basis_name == "micro" ? FunctionSpace::SemiStructuredBasis::MICRO
                                          : FunctionSpace::SemiStructuredBasis::HIGH_ORDER;

            if (!has(node, "sidesets")) return SFEM_SUCCESS;

            const Box bbox = bounding_box(mesh);
            for (auto s : node["sidesets"].children()) {
                const std::string name = read_string(s, "name", "");
                if (name.empty()) {
                    fprintf(stderr, "Playground: every sideset needs a name\n");
                    return SFEM_FAILURE;
                }

                if (has(s, "file")) {
                    lookup.named[name] = {Sideset::create_from_file(comm, smesh::Path(config.resolve(read_string(s, "file", ""))))};
                } else if (has(s, "plane")) {
                    auto        plane = s["plane"];
                    const int   axis  = axis_of(read_string(plane, "axis", ""));
                    const auto  at    = read_string(plane, "at", "");
                    if (axis < 0 || at.empty()) {
                        fprintf(stderr, "Playground: sideset %s: plane needs an axis (x, y, z) and at (min, max, a value)\n", name.c_str());
                        return SFEM_FAILURE;
                    }
                    const real_t lo     = bbox.lo[axis];
                    const real_t hi     = bbox.hi[axis];
                    const real_t target = at == "min" ? lo : at == "max" ? hi : (real_t)std::stod(at);
                    const real_t tol    = read<real_t>(plane, "tol", real_t(1e-6)) * std::max(hi - lo, real_t(1e-30));
                    // Only the faces of one block's elements, where a plane cuts several bodies.
                    std::vector<std::string> blocks;
                    if (has(plane, "block")) {
                        blocks.push_back(read_string(plane, "block", ""));
                        if (!mesh->find_block(blocks[0])) {
                            std::string names;
                            for (const auto &b : mesh->blocks()) names += (names.empty() ? "" : ", ") + b->name();
                            fprintf(stderr, "Playground: sideset %s: no block %s (%s)\n", name.c_str(), blocks[0].c_str(), names.c_str());
                            return SFEM_FAILURE;
                        }
                    }

                    // Only the faces within `radius` of `center` in the plane (by their barycentre): a
                    // disc of it.
                    const auto   center = read_list<real_t>(plane, "center", {});
                    const real_t radius = read<real_t>(plane, "radius", 0);
                    if (has(plane, "center") != has(plane, "radius") || (has(plane, "center") && (center.size() != 3 || radius <= 0))) {
                        fprintf(stderr, "Playground: sideset %s: a disc of the plane needs a center [x, y, z] and a positive radius\n", name.c_str());
                        return SFEM_FAILURE;
                    }
                    const bool disc = has(plane, "center");

                    lookup.named[name] = Sideset::create_from_selector(
                            mesh,
                            [=](const geom_t px, const geom_t py, const geom_t pz) -> bool {
                                const geom_t p[3] = {px, py, pz};
                                if (std::abs(p[axis] - target) > tol) return false;
                                if (!disc) return true;
                                real_t r2 = 0;
                                for (int d = 0; d < 3; ++d) {
                                    if (d != axis) r2 += (p[d] - center[d]) * (p[d] - center[d]);
                                }
                                return r2 <= radius * radius;
                            },
                            blocks);
                } else {
                    fprintf(stderr, "Playground: sideset %s needs a plane or a file\n", name.c_str());
                    return SFEM_FAILURE;
                }

                if (lookup.named[name].empty()) {
                    fprintf(stderr, "Playground: sideset %s is empty\n", name.c_str());
                    return SFEM_FAILURE;
                }
            }
            return SFEM_SUCCESS;
        }

        /// A list of conditions, given in the case or as {file: path} to a YAML document whose `key`
        /// holds it. The document is kept: the conditions are read from its nodes.
        ryml::ConstNodeRef conditions(const ElasticityCase &config, const ryml::ConstNodeRef &node, const char *key) {
            if (!node.is_map() || !node.has_child("file")) return node;

            const std::string path = config.resolve(read_string(node, "file", ""));
            std::ifstream     is(path);
            if (!is.good()) {
                fprintf(stderr, "Playground: unable to read %s\n", path.c_str());
                return ryml::ConstNodeRef();
            }
            std::stringstream contents;
            contents << is.rdbuf();
            documents.push_back(ryml::parse_in_arena(ryml::to_csubstr(contents.str())));
            auto root = documents.back().crootref();
            if (!root.is_map() || !root.has_child(ryml::to_csubstr(key))) {
                fprintf(stderr, "Playground: %s has no %s\n", path.c_str(), key);
                return ryml::ConstNodeRef();
            }
            return root[ryml::to_csubstr(key)];
        }

        /// The `blocks: [{name, density}]` of `node`: the blocks whose density is not the common one.
        int read_block_densities(const ryml::ConstNodeRef &node, const char *path, std::map<std::string, real_t> &density) {
            if (!has(node, "blocks")) return SFEM_SUCCESS;
            for (auto entry : node["blocks"].children()) {
                const auto name = read_string(entry, "name", "");
                if (!mesh->find_block(name) || !has(entry, "density")) {
                    fprintf(stderr,
                            "Playground: %s.blocks needs the name of a block of the mesh and its density (got \"%s\")\n",
                            path,
                            name.c_str());
                    return SFEM_FAILURE;
                }
                density[name] = read<real_t>(entry, "density", 1);
            }
            return SFEM_SUCCESS;
        }

        int build_function(const ElasticityCase &config) {
            auto root = config.root();

            if (packed && !renumber) {
                // Packed in the numbering on disk, for cases that bring per-node data of their own.
                auto packed_mesh = FunctionSpace::PackedMesh::create(mesh, {}, false);
                if (!packed_mesh) return SFEM_FAILURE;
                // The kernels index the state by the packs' numbering, the mesh keeps its own,
                // and nothing translates between them: that holds only where the packing keeps
                // every node where it is.
                const idx_t *const map = packed_mesh->node_map()->data();
                for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) {
                    if (map[i] != (idx_t)i) {
                        fprintf(stderr,
                                "Playground: packing reorders this mesh's nodes, which mesh.renumber: false forbids; "
                                "use mesh.renumber: true (written fields keep their file ids in node_mapping) or "
                                "mesh.packed: false\n");
                        return SFEM_FAILURE;
                    }
                }
                fs = FunctionSpace::create(packed_mesh, mesh->spatial_dimension());
            } else {
                fs = FunctionSpace::create(mesh, mesh->spatial_dimension());
                if (packed && fs->initialize_packed_mesh() != SFEM_SUCCESS) return SFEM_FAILURE;
            }
            fs->set_semi_structured_basis(basis);
            f = Function::create(fs);

            if (!has(root, "material")) {
                fprintf(stderr, "Playground: the case needs a material\n");
                return SFEM_FAILURE;
            }
            material = create_op_from_yaml(fs, root["material"], es);
            if (!material) {
                fprintf(stderr, "Playground: unable to create the material\n");
                return SFEM_FAILURE;
            }
            f->add_operator(material);

            auto loads = child(root, "loads");
            if (has(loads, "body_force")) {
                auto bf = loads["body_force"];
                auto op = create_op(fs, "GeneratedBodyForce", es);
                if (!op || op->initialize() != SFEM_SUCCESS) return SFEM_FAILURE;
                const real_t                  density = read<real_t>(bf, "density", 1);
                std::map<std::string, real_t> block_density;
                if (read_block_densities(bf, "loads.body_force", block_density) != SFEM_SUCCESS) return SFEM_FAILURE;
                auto g = read_list<real_t>(bf, "g", {});
                if ((int)g.size() != fs->block_size()) {
                    fprintf(stderr, "Playground: loads.body_force.g needs %d components\n", fs->block_size());
                    return SFEM_FAILURE;
                }
                for (const auto &block : mesh->blocks()) {
                    const auto own = block_density.find(block->name());
                    op->set_value_in_block(block->name(), "density", own == block_density.end() ? density : own->second);
                    for (int d = 0; d < (int)g.size(); ++d) {
                        op->set_value_in_block(block->name(), ("g" + std::to_string(d)).c_str(), g[d]);
                    }
                }
                f->add_operator(op);
            }

            lookup.base_dir = config.base_dir();
            if (has(loads, "neumann")) {
                auto list = conditions(config, loads["neumann"], "neumann_conditions");
                if (!list.readable()) return SFEM_FAILURE;
                auto neumann = NeumannConditions::create_from_yaml(fs, list, lookup);
                if (!neumann) return SFEM_FAILURE;
                // Every condition's own profile, times the loads' common one. On the device the
                // conditions' values stay on the host object, which the device op reads.
                LoadProfile scale;
                if (has(loads, "profile") && LoadProfile::from_yaml(loads["profile"], scale, config.base_dir()) != SFEM_SUCCESS) {
                    return SFEM_FAILURE;
                }
                std::shared_ptr<Op> op = neumann;
#ifdef SFEM_ENABLE_CUDA
                if (es == EXECUTION_SPACE_DEVICE) op = to_device(neumann);
#endif
                if (!op) return SFEM_FAILURE;
                f->add_operator(op);
                time_dependent.push_back([neumann, scale](const real_t t) { return neumann->set_time(t, scale.value(t)); });
            }

            if (has(root, "dirichlet_conditions")) {
                auto list = conditions(config, root["dirichlet_conditions"], "dirichlet_conditions");
                if (!list.readable()) return SFEM_FAILURE;
                // What makes a new mesh does not keep the numbers of the file's nodes. Refined whole, a
                // mesh keeps its nodes first and in order.
                auto       mesh_node = child(root, "mesh");
                const bool refined   = promoted || read<int>(mesh_node, "refine", 0) > 0;
                const bool reordered = read_string(mesh_node, "reorder", "none") != "none";
                if (reordered || (refined && !read_list<std::string>(mesh_node, "blocks", {}).empty())) {
                    for (auto c : list.children()) {
                        if (read_string(c, "type", "") == "sideset") continue;
                        fprintf(stderr,
                                "Playground: a list of nodes names them by their numbers in the mesh file, which %s does "
                                "not keep; use a sideset\n",
                                reordered ? "mesh.reorder" : "mesh.blocks with mesh.refine or mesh.promote_to_p2");
                        return SFEM_FAILURE;
                    }
                }
                auto dirichlet = DirichletConditions::create_from_yaml(fs, list, lookup);
                if (!dirichlet) return SFEM_FAILURE;
#ifdef SFEM_ENABLE_CUDA
                if (es == EXECUTION_SPACE_DEVICE) {
                    // The host conditions keep the profile; the device copy is refreshed after it.
                    auto d = to_device(dirichlet);
                    f->add_constraint(d);
                    if (has_profile(list)) {
                        time_dependent.push_back([dirichlet, d](const real_t t) {
                            if (dirichlet->set_time(t) != SFEM_SUCCESS) return SFEM_FAILURE;
                            return refresh_device(*d);
                        });
                    }
                } else
#endif
                {
                    f->add_constraint(dirichlet);
                    time_dependent.push_back([dirichlet](const real_t t) { return dirichlet->set_time(t); });
                }
                host_dirichlet = dirichlet;
            }
            return SFEM_SUCCESS;
        }

        int build_constraints(const ElasticityCase &config) {
            auto root = config.root();
            if (!has(root, "constraints")) return SFEM_SUCCESS;

            for (auto c : root["constraints"].children()) {
                const auto type = read_string(c, "type", "");
                if (type != "rotation") {
                    fprintf(stderr, "Playground: unknown constraint \"%s\" (rotation)\n", type.c_str());
                    return SFEM_FAILURE;
                }
                const auto name     = read_string(c, "sideset", "");
                auto       sidesets = lookup.find(name);
                const int  axis     = axis_of(read_string(c, "axis", ""));
                auto       center   = read_list<real_t>(c, "center", {0, 0, 0});
                const bool torque   = has(c, "control");
                if (sidesets.empty() || axis < 0 || center.size() != 3 || has(c, "angle") == torque) {
                    fprintf(stderr,
                            "Playground: a rotation needs a named sideset, an axis (x, y, z), a center [x, y, z], and an "
                            "angle or a torque control\n");
                    return SFEM_FAILURE;
                }
                LoadProfile profile;
                if (has(c, "profile") && LoadProfile::from_yaml(c["profile"], profile, config.base_dir()) != SFEM_SUCCESS) return SFEM_FAILURE;

                auto rotation = Rotation::create(
                        fs, sidesets, axis, center.data(), read<real_t>(c, "angle", 0), profile, read<bool>(c, "hold_axial", false));
                if (!rotation) return SFEM_FAILURE;
                if (es != EXECUTION_SPACE_HOST) {
                    // On the device the rotation prescribes through a device copy of its conditions,
                    // refreshed after each set_time.  The torque is computed on host vectors.
                    if (torque || has(c, "release")) {
                        fprintf(stderr, "Playground: a torque-controlled or released rotation is host only\n");
                        return SFEM_FAILURE;
                    }
                    auto d = to_device(rotation->conditions());
                    f->add_constraint(d);
                    time_dependent.push_back([rotation, d](const real_t t) {
                        if (rotation->set_time(t) != SFEM_SUCCESS) return SFEM_FAILURE;
                        return refresh_device(*d);
                    });
                    rotations.push_back(rotation);  // its angles and nodes (the constraint_blend predictor)
                    continue;
                }
                f->add_constraint(rotation);
                rotations.push_back(rotation);
                if (torque) {
                    // The profile scales the torque, and the control sets the angle.
                    if (torque_controlled) {
                        fprintf(stderr, "Playground: one rotation at most may be torque controlled\n");
                        return SFEM_FAILURE;
                    }
                    auto control           = c["control"];
                    torque_controlled      = rotation;
                    torque_control.torque  = read<real_t>(control, "torque", 0);
                    torque_control.tol     = read<real_t>(control, "tol", torque_control.tol);
                    torque_control.max_it  = read<int>(control, "max_it", torque_control.max_it);
                    torque_control.profile = profile;
                    if (torque_control.torque == 0) {
                        fprintf(stderr, "Playground: a torque control needs a non-zero torque\n");
                        return SFEM_FAILURE;
                    }
                    // Untwisted until the control's first solve.
                    if (rotation->set_angle(0) != SFEM_SUCCESS) return SFEM_FAILURE;
                } else {
                    time_dependent.push_back([rotation](const real_t t) { return rotation->set_time(t); });
                }
                if (has(c, "release")) releases.push_back({rotation, read<real_t>(c, "release", 0)});
            }
            return SFEM_SUCCESS;
        }

        int build_fields(const ElasticityCase &config) {
            auto root = config.root();
            if (!has(root, "fields")) return SFEM_SUCCESS;

            for (auto field : root["fields"].children()) {
                const auto name = read_string(field, "name", "");
                if (name.empty()) {
                    fprintf(stderr, "Playground: every field needs a name\n");
                    return SFEM_FAILURE;
                }

                if (has(field, "file")) {
                    const ptrdiff_t n      = read<ptrdiff_t>(field, "values_per_element", 9) * mesh->n_elements();
                    auto            values = create_host_buffer<real_t>(n);
                    if (read_state_field(config.resolve(read_string(field, "file", "")), n, values->data()) != SFEM_SUCCESS) {
                        return SFEM_FAILURE;
                    }
                    material->set_field(name.c_str(), values, 0);
                } else if (has(field, "inclusion")) {
                    // An active strain a11 along x inside a ball, a11(t) = 1 - (1 - a11) profile(t).
                    auto inclusion = field["inclusion"];
                    const Box bbox = bounding_box(mesh);
                    auto      lo   = bbox.lo;
                    auto      hi   = bbox.hi;
                    real_t span    = std::min(hi[0] - lo[0], std::min(hi[1] - lo[1], hi[2] - lo[2]));
                    auto center    = read_list<real_t>(inclusion, "center",
                                                     {(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2});
                    const real_t radius = read<real_t>(inclusion, "radius", span / 4);
                    const real_t a11    = read<real_t>(inclusion, "a11", real_t(0.5));
                    LoadProfile  profile;
                    if (has(field, "profile") && LoadProfile::from_yaml(field["profile"], profile, config.base_dir()) != SFEM_SUCCESS) {
                        return SFEM_FAILURE;
                    }
                    if (center.size() != 3) {
                        fprintf(stderr, "Playground: fields.inclusion.center needs three coordinates\n");
                        return SFEM_FAILURE;
                    }

                    auto values = create_host_buffer<real_t>(9 * mesh->n_elements());
                    auto op     = material;
                    auto m      = mesh;
                    time_dependent.push_back([=](const real_t t) {
                        const real_t c[3] = {center[0], center[1], center[2]};
                        fill_inclusion(m, c, radius, 1 - (1 - a11) * profile.value(t), values->data());
                        op->set_field(name.c_str(), values, 0);
                        return SFEM_SUCCESS;
                    });
                } else {
                    fprintf(stderr, "Playground: field %s needs a file or an inclusion\n", name.c_str());
                    return SFEM_FAILURE;
                }
            }
            return SFEM_SUCCESS;
        }

        /// output.checkpoint: a checkpoint every `every_steps` committed steps, or at the first
        /// one `every_seconds` after the last, and at the end; at the first committed step after
        /// `wall_limit` seconds or a SIGTERM, a checkpoint and the run stops
        /// (SFEM_STOPPED_FOR_RESTART). Added after every other observer, so the files they append
        /// to are at this step when their lengths are saved. With `async` the file is written while
        /// the run goes on, and completed at the next checkpoint or at the end.
        class CheckpointWriter final : public StepObserver {
        public:
            explicit CheckpointWriter(const Impl &impl)
                : impl_(impl), start_(std::chrono::steady_clock::now()), last_(start_) {
                terminate_requested = 0;
                previous_           = std::signal(SIGTERM, request_terminate);
            }

            ~CheckpointWriter() override {
                if (pending_) pending_->finish();  // collective: every rank releases its playground
                std::signal(SIGTERM, previous_ == SIG_ERR ? SIG_DFL : previous_);
            }

            int committed(const StepRecord &record) override {
                const auto &o    = impl_.checkpoint_options;
                const auto  now  = std::chrono::steady_clock::now();
                const auto  secs = [&](const std::chrono::steady_clock::time_point a) {
                    return std::chrono::duration<double>(now - a).count();
                };
                // Decided by all ranks together: one rank's signal or clock stops every rank.
                int due[3] = {terminate_requested != 0,
                              o.wall_limit > 0 && secs(start_) >= (double)o.wall_limit,
                              o.every_seconds > 0 && secs(last_) >= (double)o.every_seconds};
                auto comm = impl_.mesh->comm();
                if (comm->size() > 1) comm->max(due, 3, smesh::TypeToEnum<int>::value());
                // The last step ends the run anyway: its checkpoint is written, nothing stops.
                const bool stop = (due[0] || due[1]) && !record.last;
                const bool write =
                        stop || due[2] || record.last || (o.every_steps > 0 && record.step % o.every_steps == 0);
                if (!write) return SFEM_SUCCESS;

                if (pending_) {
                    const int err = pending_->finish();
                    pending_.reset();
                    if (err != SFEM_SUCCESS) return SFEM_FAILURE;
                }
                auto c = Checkpoint::create(comm, o, record.step, record.t);
                if (!c) return SFEM_FAILURE;
                int err = impl_.write_state(*c) != SFEM_SUCCESS;
                if (comm->size() > 1) err = comm->max(err);
                if (err || c->write() != SFEM_SUCCESS) return SFEM_FAILURE;
                last_ = now;
                if (o.async && !stop && !record.last) {
                    pending_ = c;
                } else if (c->finish() != SFEM_SUCCESS) {
                    return SFEM_FAILURE;
                }
                if (comm->rank() == 0 && log_enabled(LOG_SOLID, LOG_NORMAL)) {
                    log_printf(LOG_SOLID, LOG_NORMAL, LOG_SUMMARY, "checkpoint %s (step %d, t = %g)%s", c->file().c_str(), record.step,
                               (double)record.t, stop ? (due[0] ? ", stopping on SIGTERM" : ", stopping at the wall limit") : "");
                }
                return stop ? SFEM_STOPPED_FOR_RESTART : SFEM_SUCCESS;
            }

            int failed(const StepRecord &) override {
                // The step is retried or the run ends: the last checkpoint is completed either way.
                if (!pending_) return SFEM_SUCCESS;
                const int err = pending_->finish();
                pending_.reset();
                return err;
            }

        private:
            const Impl                                &impl_;
            std::chrono::steady_clock::time_point      start_, last_;
            std::shared_ptr<Checkpoint>                pending_;
            void                                     (*previous_)(int){SIG_DFL};
        };

        /// The state a checkpoint carries: what this rank holds, then the stepper's position and
        /// its observers'. A part that does not save itself fails the checkpoint.
        int write_state(Checkpoint &c) const {
            const uint64_t ids = node_ids_hash();
            if (c.put_numbers("playground", {{"n_dofs", (double)fs->n_dofs()}, {"node_ids_hash", (double)(ids >> 11)}}) ||
                c.put("x", x)) {
                return SFEM_FAILURE;
            }
            if (scheme && scheme->write_state(c) != SFEM_SUCCESS) {
                fprintf(stderr, "Playground: the time scheme cannot save its state\n");
                return SFEM_FAILURE;
            }
            if (auto history = std::dynamic_pointer_cast<HistoryDependent>(material)) {
                if (history->write_history(c) != SFEM_SUCCESS) return SFEM_FAILURE;
            }
            if (nonlinear->write_state(c) != SFEM_SUCCESS) return SFEM_FAILURE;
            return stepper->write_state(c);
        }

        /// The state a checkpoint carries, in place of what the initial conditions set; on the same
        /// ranks, each with the nodes it had.
        int read_state(const Checkpoint &c) {
            std::map<std::string, double> numbers;
            double                        n_dofs = 0, ids = 0;
            int                           err = c.get_numbers("playground", numbers) || checkpoint_number(numbers, "n_dofs", &n_dofs) ||
                      checkpoint_number(numbers, "node_ids_hash", &ids);
            if (!err && ((ptrdiff_t)n_dofs != fs->n_dofs() || (uint64_t)ids != (node_ids_hash() >> 11))) {
                fprintf(stderr, "Playground: rank %d: the checkpoint %s holds %g dofs of other nodes (this rank: %td)\n",
                        mesh->comm()->rank(), c.file().c_str(), n_dofs, fs->n_dofs());
                err = 1;
            }
            err = err || c.get("x", x);
            if (!err && scheme && scheme->read_state(c) != SFEM_SUCCESS) {
                fprintf(stderr, "Playground: the time scheme cannot read its state from %s\n", c.file().c_str());
                err = 1;
            }
            if (!err) {
                if (auto history = std::dynamic_pointer_cast<HistoryDependent>(material)) err = history->read_history(c) != SFEM_SUCCESS;
            }
            err = err || nonlinear->read_state(c) != SFEM_SUCCESS;
            err = err || stepper->read_state(c) != SFEM_SUCCESS;
            auto comm = mesh->comm();
            if (comm->size() > 1) err = comm->max(int(err));
            if (err) return SFEM_FAILURE;
            if (comm->rank() == 0 && log_enabled(LOG_SETUP, LOG_NORMAL)) {
                log_printf(LOG_SETUP, LOG_NORMAL, LOG_SUMMARY, "Playground: restarted from %s at t = %g (step %d)", c.file().c_str(),
                           (double)stepper->t(), stepper->step());
            }
            return SFEM_SUCCESS;
        }

        /// This rank's nodes, by their ids in the file (its global ids): a checkpoint is read back on
        /// ranks that hold the same nodes in the same order.
        uint64_t node_ids_hash() const {
            auto ids = mesh->node_mapping();
            if (!ids) return (uint64_t)mesh->n_nodes();
            return checkpoint_hash(ids->data(), ids->size() * sizeof(*ids->data()));
        }

        int initial_conditions(const ElasticityCase &config) {
            auto node = child(config.root(), "initial_conditions");
            if (!node.readable()) return SFEM_SUCCESS;
            if (promoted) {
                // Its nodes have no ids in the file's numbering: the fields would be read into the
                // wrong nodes. A mesh promoted on disk (mesh_promote TET10) keeps one numbering.
                fprintf(stderr,
                        "Playground: initial_conditions on a mesh promoted here (mesh.promote_to_p2); promote the "
                        "mesh file instead (mesh_promote TET10 <in> <out>)\n");
                return SFEM_FAILURE;
            }

            // The files speak the numbering on disk: the mesh's node_mapping names each node's entry
            // there, after a block-selective read or packing's renumbering. Distributed, every rank
            // reads the whole file and takes its nodes, ghosts included, by their ids in it.
            const auto file_ids = fs->file_node_ids();
            if (!file_ids) {
                fprintf(stderr, "Playground: initial_conditions need the file id of every node\n");
                return SFEM_FAILURE;
            }
            const idx_t *const file_nodes = file_ids->data();

            auto read_into = [&](const ryml::ConstNodeRef &entry, real_t *const out) {
                const ptrdiff_t ndofs = fs->n_dofs();
                auto            host  = create_host_buffer<real_t>(ndofs);
                int             status;
                if (has(entry, "file")) {
                    status = read_state_field(config.resolve(read_string(entry, "file", "")), ndofs, host->data(), fs->block_size(), file_nodes);
                } else if (has(entry, "components")) {
                    std::string paths;
                    for (const auto &p : read_list<std::string>(entry, "components", {})) {
                        paths += (paths.empty() ? "" : ",") + config.resolve(p);
                    }
                    status = read_state_field_components(paths, mesh->n_nodes(), fs->block_size(), host->data(), file_nodes);
                } else {
                    fprintf(stderr, "Playground: an initial condition needs a file or components\n");
                    return SFEM_FAILURE;
                }
                if (status != SFEM_SUCCESS) return status;
#ifdef SFEM_ENABLE_CUDA
                if (es == EXECUTION_SPACE_DEVICE) {
                    sfem::blas<real_t>(es)->copy(ndofs, smesh::to_device(host)->data(), out);
                    return SFEM_SUCCESS;
                }
#endif
                std::copy(host->data(), host->data() + ndofs, out);
                return SFEM_SUCCESS;
            };

            SharedBuffer<real_t> state, velocity, acceleration;
            if (newmark) {
                state        = newmark->state();
                velocity     = newmark->velocity();
                acceleration = newmark->acceleration();
            } else if (auto bdf2 = std::dynamic_pointer_cast<BDF2Scheme>(scheme)) {
                state    = bdf2->state();
                velocity = bdf2->velocity();
            } else if (auto be = std::dynamic_pointer_cast<BackwardEulerScheme>(scheme)) {
                state = be->state();
            }

            if (has(node, "displacement")) {
                if (read_into(node["displacement"], x->data()) != SFEM_SUCCESS) return SFEM_FAILURE;
                if (state) sfem::blas<real_t>(es)->copy(fs->n_dofs(), x->data(), state->data());
                // A material with a history starts at rest in the initial configuration, relaxed
                // there, rather than strained into it within the first step.
                if (auto history = std::dynamic_pointer_cast<HistoryDependent>(material)) history->reset_history(x->data());
            }
            if (has(node, "velocity")) {
                if (!velocity) {
                    fprintf(stderr, "Playground: an initial velocity needs a Newmark or BDF2 scheme\n");
                    return SFEM_FAILURE;
                }
                if (read_into(node["velocity"], velocity->data()) != SFEM_SUCCESS) return SFEM_FAILURE;
            }
            if (has(node, "acceleration")) {
                // Newmark starts from it; without one it starts from the balance of the forces.
                if (!acceleration) {
                    fprintf(stderr, "Playground: an initial acceleration needs a Newmark scheme\n");
                    return SFEM_FAILURE;
                }
                if (read_into(node["acceleration"], acceleration->data()) != SFEM_SUCCESS) return SFEM_FAILURE;
            }
            return SFEM_SUCCESS;
        }

        /// An interval at the start far shorter than a step, and far above rounding.
        real_t start_interval() const { return stepper->options().dt * (sizeof(real_t) == 8 ? real_t(1e-3) : real_t(0.1)); }

        /// The rates Newmark starts from where initial_conditions gives none: on the prescribed dofs
        /// those of the prescribed motion, elsewhere the acceleration that balances the forces present
        /// at the start (NewmarkScheme::balance_acceleration).
        int start_newmark(const ElasticityCase &config) {
            auto            given    = child(config.root(), "initial_conditions");
            const bool      given_v  = given.readable() && has(given, "velocity");
            const bool      given_a  = given.readable() && has(given, "acceleration");
            const real_t    t0       = stepper->options().t0;
            const ptrdiff_t ndofs    = fs->n_dofs();
            auto            blas     = sfem::blas<real_t>(es);
            auto            set_time = [&](const real_t t) {
                for (size_t i = 0; i < n_conditions; ++i) {
                    if (time_dependent[i](t) != SFEM_SUCCESS) return SFEM_FAILURE;
                }
                return SFEM_SUCCESS;
            };

            // One-sided differences of the prescribed values; the conditions are left at t0.
            const real_t         h = start_interval();
            SharedBuffer<real_t> w[3];
            for (int k = 2; k >= 0; --k) {
                if (set_time(t0 + k * h) != SFEM_SUCCESS) return SFEM_FAILURE;
                auto at = create_buffer<real_t>(ndofs, es);
                blas->copy(ndofs, x->data(), at->data());
                if (f->apply_constraints(at->data()) != SFEM_SUCCESS) return SFEM_FAILURE;
                w[k] = at;
#ifdef SFEM_ENABLE_CUDA
                if (es == EXECUTION_SPACE_DEVICE) w[k] = smesh::to_host(at);
#endif
            }
            auto                v  = create_host_buffer<real_t>(ndofs);
            auto                a  = create_host_buffer<real_t>(ndofs);
            const real_t *const w0 = w[0]->data(), *const w1 = w[1]->data(), *const w2 = w[2]->data();
            real_t *const vp = v->data(), *const ap = a->data();
#pragma omp parallel for
            for (ptrdiff_t i = 0; i < ndofs; ++i) {
                const real_t d1 = w1[i] - w0[i], d2 = w2[i] - w1[i];
                // Values that jump right after t0 have no rate.
                const bool jump = std::abs(d2) < real_t(0.1) * std::abs(d1);
                vp[i]           = jump ? 0 : (3 * d1 - d2) / (2 * h);
                ap[i]           = jump ? 0 : (d2 - d1) / (h * h);
            }
#ifdef SFEM_ENABLE_CUDA
            if (es == EXECUTION_SPACE_DEVICE) {
                v = smesh::to_device(v);
                a = smesh::to_device(a);
            }
#endif
            if (!given_v && f->copy_constrained_dofs(v->data(), newmark->velocity()->data()) != SFEM_SUCCESS) return SFEM_FAILURE;
            if (given_a) return SFEM_SUCCESS;
            if (f->copy_constrained_dofs(a->data(), newmark->acceleration()->data()) != SFEM_SUCCESS) return SFEM_FAILURE;

            // The stress of a strained start is the relaxed one only within a step, of no length here;
            // the history goes back to rest for the first one.
            auto history = child(given, "displacement").readable() ? std::dynamic_pointer_cast<HistoryDependent>(material) : nullptr;
            if (history) history->begin_step(t0, h, x->data());
            const int status = newmark->balance_acceleration(f);
            if (history) history->reset_history(x->data());
            if (status != SFEM_SUCCESS) {
                fprintf(stderr,
                        "Playground: the initial acceleration could not be computed; initial_conditions.acceleration gives "
                        "one\n");
                return SFEM_FAILURE;
            }
            return SFEM_SUCCESS;
        }

        /// The contact (contact.backend), built on the regime's plain scheme and the solver's
        /// options: its backend may wrap the scheme and gives Newton's step.
        int build_contact(const ElasticityCase &config, const std::string &regime) {
            auto node = child(config.root(), "contact");
            if (!node.readable()) return SFEM_SUCCESS;
            BodyBox    box;
            const Box  b = bounding_box(mesh);
            for (int d = 0; d < 3; ++d) {
                box.lo[d] = b.lo[d];
                box.hi[d] = b.hi[d];
            }
            ContactBuild build{config, node, regime, f, es, lookup, packed && renumber, scheme, consistent_mass, box, newton_options, linear};
            if (sfem::build_contact(build, &contact) != SFEM_SUCCESS) return SFEM_FAILURE;
            if (contact.scheme) scheme = contact.scheme;
            for (auto &set : contact.time_dependent) time_dependent.push_back(set);
            has_contact = true;
            return SFEM_SUCCESS;
        }

        int build_scheme(const ElasticityCase &config, const std::string &regime) {
            auto history = std::dynamic_pointer_cast<HistoryDependent>(material);
            if (regime == "steady" && history) {
                fprintf(stderr, "Playground: the material carries a history, which a steady solve has no time for\n");
                return SFEM_FAILURE;
            }
            if (regime != "dynamic") return SFEM_SUCCESS;

            auto        dynamics = child(config.root(), "dynamics");
            const auto  type     = read_string(dynamics, "scheme", "newmark");
            const real_t density = read<real_t>(dynamics, "density", 1);
            std::map<std::string, real_t> block_density;
            if (read_block_densities(dynamics, "dynamics", block_density) != SFEM_SUCCESS) return SFEM_FAILURE;
            const auto   mass    = read_string(dynamics, "mass", "lumped");
            if (mass != "lumped" && mass != "consistent") {
                fprintf(stderr, "Playground: unknown mass \"%s\" (lumped or consistent)\n", mass.c_str());
                return SFEM_FAILURE;
            }
            const bool consistent = mass == "consistent";
            consistent_mass       = consistent;
            // Backward Euler carries no inertia (a contact backend refuses the consistent mass).
            if (has(dynamics, "max_order") && type != "bdf2") {
                fprintf(stderr, "Playground: dynamics.max_order is BDF2's (dynamics.scheme bdf2)\n");
                return SFEM_FAILURE;
            }
            if (consistent && type == "backward_euler") {
                fprintf(stderr, "Playground: the consistent mass needs Newmark or BDF2\n");
                return SFEM_FAILURE;
            }

            if (type == "newmark") {
                const real_t beta  = read<real_t>(dynamics, "beta", real_t(0.25));
                const real_t gamma = read<real_t>(dynamics, "gamma", real_t(0.5));
                // Unconditionally stable only for beta >= gamma/2 >= 1/4; the damped pairing for
                // gamma > 1/2 is beta = (gamma + 1/2)^2 / 4.
                if (gamma < real_t(0.5) || beta < gamma / 2) {
                    fprintf(stderr,
                            "Playground: Newmark is unconditionally stable only for beta >= gamma/2 >= 1/4, but "
                            "beta = %g and gamma = %g; use beta = (gamma + 1/2)^2/4 = %g, or gamma = 0.5\n",
                            (double)beta,
                            (double)gamma,
                            (double)((gamma + real_t(0.5)) * (gamma + real_t(0.5)) / 4));
                    return SFEM_FAILURE;
                }
                auto newmark = std::make_shared<NewmarkScheme>(fs, es);
                newmark->set_beta(beta);
                newmark->set_gamma(gamma);
                newmark->set_density(density);
                for (const auto &block : block_density) newmark->set_density(block.first, block.second);
                newmark->set_consistent_mass(consistent);
                if (newmark->initialize() != SFEM_SUCCESS) return SFEM_FAILURE;
                scheme        = newmark;
                this->newmark = newmark;
            } else if (type == "bdf2") {
                // max_order 1: every step BDF2's startup step, the elastodynamic backward Euler.
                const int order = read<int>(dynamics, "max_order", 2);
                if (order != 1 && order != 2) {
                    fprintf(stderr, "Playground: dynamics.max_order is 1 or 2\n");
                    return SFEM_FAILURE;
                }
                auto bdf2 = std::make_shared<BDF2Scheme>(fs, es);
                bdf2->set_max_order(order);
                bdf2->set_density(density);
                for (const auto &block : block_density) bdf2->set_density(block.first, block.second);
                bdf2->set_consistent_mass(consistent);
                if (bdf2->initialize() != SFEM_SUCCESS) return SFEM_FAILURE;
                scheme = bdf2;
            } else if (type == "backward_euler") {
                auto be = std::make_shared<BackwardEulerScheme>(fs, es);
                if (be->initialize() != SFEM_SUCCESS) return SFEM_FAILURE;
                scheme = be;
            } else {
                fprintf(stderr, "Playground: unknown scheme \"%s\" (newmark, bdf2, backward_euler)\n", type.c_str());
                return SFEM_FAILURE;
            }
            return SFEM_SUCCESS;
        }

        /// The material steps with the scheme, the contact's if it wraps the regime's.
        int attach_scheme() {
            if (!scheme) return SFEM_SUCCESS;
            auto steppable = std::dynamic_pointer_cast<TimeSteppable>(material);
            if (!steppable) {
                fprintf(stderr, "Playground: material %s cannot hold a time scheme\n", material->name());
                return SFEM_FAILURE;
            }
            steppable->set_time_scheme(scheme);
            return SFEM_SUCCESS;
        }

        /// solver: Newton's and the linear solver's options, which the contact's step also takes.
        int read_solver_options(const ElasticityCase &config) {
            auto solver = child(config.root(), "solver");
            auto nn     = child(solver, "newton");
            auto ln     = child(solver, "linear");

            newton_options.max_it            = read<int>(nn, "max_it", newton_options.max_it);
            newton_options.fixed_iterations  = read<bool>(nn, "fixed_iterations", newton_options.fixed_iterations);
            newton_options.atol              = read<real_t>(nn, "atol", newton_options.atol);
            newton_options.rtol              = read<real_t>(nn, "rtol", newton_options.rtol);
            newton_options.divergence_factor = read<real_t>(nn, "divergence_factor", newton_options.divergence_factor);
            newton_options.merit             = read_string(nn, "merit", newton_options.merit);
            {
                const auto projection = read_string(nn, "tangent_projection", "none");
                if (projection == "none") {
                    newton_options.tangent_projection = TangentProjection::NONE;
                } else if (projection == "on_failure") {
                    newton_options.tangent_projection = TangentProjection::ON_FAILURE;
                } else if (projection == "always") {
                    newton_options.tangent_projection = TangentProjection::ALWAYS;
                } else {
                    fprintf(stderr,
                            "Playground: unknown solver.newton.tangent_projection \"%s\" (none, on_failure, always)\n",
                            projection.c_str());
                    return SFEM_FAILURE;
                }
            }
            newton_options.project_below_alpha =
                    read<real_t>(nn, "project_below_alpha", newton_options.project_below_alpha);
            // A fraction of the step: 1 or more would discard every step the line search shortens.
            if (!(newton_options.project_below_alpha >= 0 && newton_options.project_below_alpha < 1)) {
                fprintf(stderr, "Playground: solver.newton.project_below_alpha must be in [0, 1)\n");
                return SFEM_FAILURE;
            }
            if (has(nn, "project_below_alpha") && newton_options.tangent_projection != TangentProjection::ON_FAILURE &&
                mesh->comm()->rank() == 0 && log_enabled(LOG_SETUP, LOG_NORMAL)) {
                log_printf(LOG_SETUP,
                           LOG_NORMAL,
                           LOG_SUMMARY,
                           "Playground: solver.newton.project_below_alpha is ignored without tangent_projection: on_failure");
            }
            verbose                          = read<bool>(nn, "verbose", true);
            // A linear problem is solved by its first step, which needs no merit to judge it.
            newton_options.line_search.enabled = !f->is_linear();
            if (has(nn, "line_search")) {
                auto ls                            = nn["line_search"];
                newton_options.line_search.enabled = read<bool>(ls, "enabled", newton_options.line_search.enabled);
                newton_options.line_search.steps   = read_list<real_t>(ls, "steps", newton_options.line_search.steps);
                newton_options.line_search.c1      = read<real_t>(ls, "c1", newton_options.line_search.c1);
                newton_options.line_search.batched = read<bool>(ls, "batched", newton_options.line_search.batched);
                newton_options.line_search.nonmonotone = read<int>(ls, "nonmonotone", newton_options.line_search.nonmonotone);
                if (newton_options.line_search.nonmonotone < 1) {
                    fprintf(stderr, "Playground: solver.newton.line_search.nonmonotone must be at least 1\n");
                    return SFEM_FAILURE;
                }
                const auto rule                    = read_string(ls, "rule", "armijo");
                if (rule != "armijo" && rule != "damped") {
                    fprintf(stderr, "Playground: unknown solver.newton.line_search.rule \"%s\" (armijo, damped)\n", rule.c_str());
                    return SFEM_FAILURE;
                }
                newton_options.line_search.rule =
                        rule == "damped" ? LineSearchOptions::Rule::DAMPED : LineSearchOptions::Rule::ARMIJO;
                newton_options.line_search.damping = read<real_t>(ls, "damping", newton_options.line_search.damping);
                if (!(newton_options.line_search.damping > 0 && newton_options.line_search.damping <= 1)) {
                    fprintf(stderr, "Playground: solver.newton.line_search.damping must be in (0, 1]\n");
                    return SFEM_FAILURE;
                }
            }
            if (newton_options.tangent_projection == TangentProjection::ON_FAILURE && newton_options.project_below_alpha > 0) {
                const auto &search = newton_options.line_search;
                if (search.rule == LineSearchOptions::Rule::DAMPED) {
                    if (mesh->comm()->rank() == 0 && log_enabled(LOG_SETUP, LOG_NORMAL)) {
                        log_printf(LOG_SETUP,
                                   LOG_NORMAL,
                                   LOG_SUMMARY,
                                   "Playground: solver.newton.project_below_alpha is ignored under line_search.rule: damped");
                    }
                } else if (search.enabled && !search.steps.empty()) {
                    // A schedule whose every step is below the fraction would have every step discarded.
                    const real_t largest = *std::max_element(search.steps.begin(), search.steps.end());
                    if (newton_options.project_below_alpha > largest) {
                        fprintf(stderr,
                                "Playground: solver.newton.project_below_alpha (%g) exceeds the largest of "
                                "solver.newton.line_search.steps (%g)\n",
                                (double)newton_options.project_below_alpha,
                                (double)largest);
                        return SFEM_FAILURE;
                    }
                }
            }

            linear.type           = read_string(ln, "type", linear.type);
            linear.format         = read_string(ln, "format", linear.format);
            linear.preconditioner = read_string(ln, "preconditioner", linear.preconditioner);
            linear.atol           = read<real_t>(ln, "atol", linear.atol);
            linear.max_it         = read<int>(ln, "max_it", linear.max_it);
            linear.storage_bytes  = read<int>(ln, "storage_bytes", linear.storage_bytes);
            linear.error_probe    = read<bool>(ln, "error_probe", linear.error_probe);
            if (has(ln, "inexact")) linear.inexact = inexact_options_from_yaml(ln["inexact"]);
            // Format SELL's values (SELLTangent): the bsr store's encodings.
            {
                const InexactOptions sell = InexactOptions::from_strings("bsr",
                                                                         read_string(child(ln, "sell"), "encoding", "f32"),
                                                                         "auto",
                                                                         "auto",
                                                                         "sell",
                                                                         read_string(child(ln, "sell"), "inertia", "auto"));
                linear.sell_encoding = sell.encoding;
                linear.sell_inertia  = sell.inertia;
            }
            // A truncated direction needs the line search to scale it.
            linear.stop_on_negative_curvature = newton_options.line_search.enabled;
            // A linear problem is solved by one Newton step, so its linear solve goes as far as
            // the Newton tolerance; a nonlinear one stops where the Newton direction stops being
            // accurate.
            linear.rtol = read<real_t>(ln, "rtol", f->is_linear() ? newton_options.rtol : linear.rtol);

            return SFEM_SUCCESS;
        }

        int build_solver() {
            if (has_contact && contact.solver) {
                // The backend's own nonlinear solver (al_self's outer loop and its Newton): solver.* is
                // not read.
                if (torque_controlled) {
                    fprintf(stderr, "Playground: a torque-controlled rotation needs Newton; the contact backend solves its steps itself\n");
                    return SFEM_FAILURE;
                }
                nonlinear = contact.solver;
                return SFEM_SUCCESS;
            }
            std::shared_ptr<LinearizedStep> step = has_contact ? contact.step : UnconstrainedStep::create(f, es, linear);
            if (!step) return SFEM_FAILURE;
            if (newton_options.tangent_projection != TangentProjection::NONE && !step->tangent_projection_supported()) {
                fprintf(stderr,
                        "Playground: solver.newton.tangent_projection needs solver.linear.format BSR or INEXACT and a "
                        "material that projects its tangent on every element of the mesh; the %s step has not\n",
                        step->name());
                return SFEM_FAILURE;
            }
            newton = std::make_shared<NewtonSolver>(f, step, newton_options);
            nonlinear = newton;
            if (torque_controlled) {
                nonlinear = std::make_shared<TorqueControl>(f, newton, torque_controlled, material, torque_control);
            }
            // Newton's iterations: with solver.newton.verbose (the default) at the solid's normal
            // level, without it at verbose.
            if (mesh->comm()->rank() == 0) {
                const bool listed = verbose;
                newton->add_monitor([listed](const NewtonIteration &it) {
                    if (!((listed && log_enabled(LOG_SOLID, LOG_NORMAL)) || log_enabled(LOG_SOLID, LOG_VERBOSE))) return;
                    if (it.iteration == 0) {
                        log_printf(LOG_SOLID,
                                   LOG_VERBOSE,
                                   LOG_PROGRESS,
                                   "  Newton %2d: |r| = %.6e (tol %.3e)",
                                   it.iteration,
                                   (double)it.measure.value,
                                   (double)it.tolerance);
                    } else {
                        // A step discarded below project_below_alpha reads ", discarded, projected": the
                        // iteration is repeated projected, and a grep for " projected," counts it.
                        log_printf(LOG_SOLID,
                                   LOG_VERBOSE,
                                   LOG_PROGRESS,
                                   "  Newton %2d: |r| = %.6e, %d linear%s%s, alpha = %g (%s)",
                                   it.iteration,
                                   (double)it.measure.value,
                                   it.linear_iterations,
                                   it.linear_capped ? " (max iterations)" : "",
                                   it.discarded ? ", discarded, projected" : it.projected ? " projected" : "",
                                   (double)it.line_search.alpha,
                                   it.discarded ? "below project_below_alpha" : to_string(it.line_search.status));
                    }
                });
            }
            return SFEM_SUCCESS;
        }

        /// time.predictor: each step's start. `scheme` (default) the time scheme's, the last state
        /// without one; `last` the last state; `constraint_blend` the two rotations' increments
        /// blended along their axis.
        int build_predictor(const ElasticityCase &config) {
            const auto type = read_string(child(config.root(), "time"), "predictor", "scheme");
            if (type == "scheme") return SFEM_SUCCESS;
            const ptrdiff_t ndofs = fs->n_dofs();
            auto            blas  = sfem::blas<real_t>(es);
            if (type == "last") {
                stepper->set_predictor([blas, ndofs](const StepContext &, const real_t *const x_n, real_t *const x) {
                    blas->copy(ndofs, x_n, x);
                    return SFEM_SUCCESS;
                });
                return SFEM_SUCCESS;
            }
            if (type != "constraint_blend") {
                fprintf(stderr, "Playground: unknown time.predictor \"%s\" (scheme, last, constraint_blend)\n", type.c_str());
                return SFEM_FAILURE;
            }
            return build_constraint_blend();
        }

        /// The start of a twist between two faces: every node of the last state turned about the
        /// rotations' common axis by their angles' increments over the step, blended linearly
        /// along the axis between the two faces (constant beyond them), the constrained values
        /// then set. For a twisted bar it is the step's rigid part, and Newton (or an outer
        /// loop's subproblem) starts from the deformation the twist imposes rather than from
        /// the faces alone (al_twist's guess).
        int build_constraint_blend() {
            if (rotations.size() != 2 || torque_controlled) {
                fprintf(stderr, "Playground: time.predictor constraint_blend needs two rotation constraints, neither torque controlled\n");
                return SFEM_FAILURE;
            }
            auto &a = rotations[0];
            auto &b = rotations[1];
            bool  same = a->axis() == b->axis();
            for (int d = 0; d < 3; ++d) same = same && std::abs(a->center()[d] - b->center()[d]) <= 1e-12;
            if (!same) {
                fprintf(stderr, "Playground: time.predictor constraint_blend needs the two rotations about one axis and center\n");
                return SFEM_FAILURE;
            }
            RotationBlendView v;
            v.axis   = a->axis();
            v.a0     = v.axis == 0 ? 1 : 0;
            v.a1     = v.axis == 2 ? 1 : 2;
            auto xyz = mesh->points()->data();
            // Each face's position along the axis: the mean over its nodes and every rank (the nodes on the host)
            real_t at[2];
            for (int k = 0; k < 2; ++k) {
                auto   nodes  = rotations[k]->nodes();
                auto   hnodes = nodes->mem_space() == smesh::MEMORY_SPACE_DEVICE ? smesh::to_host(nodes) : nodes;
                real_t sum[2] = {0, (real_t)hnodes->size()};
                for (ptrdiff_t i = 0; i < (ptrdiff_t)hnodes->size(); ++i) sum[0] += xyz[v.axis][hnodes->data()[i]];
                if (mesh->comm()->size() > 1) mesh->comm()->sum(sum, 2, smesh::TypeToEnum<real_t>::value());
                at[k] = sum[1] > 0 ? sum[0] / sum[1] : real_t(0);
            }
            if (!(std::abs(at[1] - at[0]) > 0)) {
                fprintf(stderr, "Playground: time.predictor constraint_blend needs the two rotated faces apart along the axis\n");
                return SFEM_FAILURE;
            }
            const bool device = es == EXECUTION_SPACE_DEVICE;
            auto       pts    = device ? mesh->device_points_SoA() : mesh->points();
            v.pts             = pts->data();
            v.n_nodes         = mesh->n_nodes();
            v.at0             = at[0];
            v.at1             = at[1];
            v.c0              = a->center()[v.a0];
            v.c1              = a->center()[v.a1];
            auto  rot         = rotations;
            auto  fn          = f;
#ifdef SFEM_ENABLE_CUDA
            void *stream = ExecutionContext(es).stream();
#endif
            stepper->set_predictor([=](const StepContext &context, const real_t *const x_n, real_t *const x) {
                RotationBlendView w = v;
                const real_t      t1 = context.t + context.dt;
                w.da                 = rot[0]->angle_at(t1) - rot[0]->angle_at(context.t);
                w.db                 = rot[1]->angle_at(t1) - rot[1]->angle_at(context.t);
                (void)pts;  // keeps the points alive
                if (device) {
#ifdef SFEM_ENABLE_CUDA
                    cu_rotation_blend(w, x_n, x, stream);
#endif
                } else {
#pragma omp parallel for
                    for (ptrdiff_t i = 0; i < w.n_nodes; ++i) rotation_blend_node(w, i, x_n, x);
                }
                // The faces are where the blend put them to rounding: their prescribed values, so
                // Newton does not carry a rounding-sized increment.
                fn->apply_constraints(x);
                return SFEM_SUCCESS;
            });
            return SFEM_SUCCESS;
        }

        int build_stepper(const ElasticityCase &config, const std::string &regime) {
            auto           time = child(config.root(), "time");
            StepperOptions options;
            if (regime == "steady") {
                options.dt    = 1;
                options.steps = 1;
            } else {
                options.dt = read<real_t>(time, "dt", 0);
                if (!(options.dt > 0)) {
                    fprintf(stderr, "Playground: time.dt must be positive\n");
                    return SFEM_FAILURE;
                }
                if (has(time, "steps")) {
                    options.steps = read<int>(time, "steps", 1);
                } else if (has(time, "t_end")) {
                    options.steps = (int)std::llround(read<real_t>(time, "t_end", 0) / options.dt);
                } else {
                    fprintf(stderr, "Playground: time needs steps or t_end\n");
                    return SFEM_FAILURE;
                }
                // A failed step is retried with half its length: hard contact steps need it (a
                // hemisphere impact at dt 0.08, a staircase at 0.04). BDF2's variable-step formula
                // is stable for a step at most 1 + sqrt(2) times the last, so after a shortened
                // step the steps grow back twofold at most.
                options.max_cutbacks = read<int>(time, "max_cutbacks", 4);
                if (std::dynamic_pointer_cast<BDF2Scheme>(scheme)) options.max_growth = 2;
                // Halvings kept from step to step, undone one at a time after grow_after accepted
                // steps (StepperOptions::grow_after).
                options.grow_after = read<int>(time, "grow_after", 0);
                if (options.grow_after < 0) {
                    fprintf(stderr, "Playground: time.grow_after is a count of steps, 0 (off) or more\n");
                    return SFEM_FAILURE;
                }
            }

            // A restart (restart: <checkpoint>) goes on from the checkpoint's step to the case's
            // end, on the same grid; the Prony remainder horizon stays the whole run's.
            const real_t run_length = options.steps * options.dt;
            if (has(config.root(), "restart")) {
                if (regime == "steady") {
                    fprintf(stderr, "Playground: restart needs a time-dependent regime\n");
                    return SFEM_FAILURE;
                }
                const smesh::Path path(config.resolve(read_string(config.root(), "restart", "")));
                restart = Checkpoint::open(mesh->comm(), path);
                if (!restart) return SFEM_FAILURE;
                if (restart->t() >= options.t0 + run_length - real_t(1e-10) * options.dt) {
                    fprintf(stderr, "Playground: the checkpoint is at t = %g, the end of this case's run (%g)\n", (double)restart->t(),
                            (double)(options.t0 + run_length));
                    return SFEM_FAILURE;
                }
            }
            if (has(child(config.root(), "output"), "checkpoint") && regime != "steady") {
                auto node     = child(child(config.root(), "output"), "checkpoint");
                auto &o       = checkpoint_options;
                o.path        = smesh::Path(config.resolve(read_string(node, "path", "checkpoint")));
                o.every_steps = read<int>(node, "every_steps", 0);
                o.every_seconds = read<real_t>(node, "every_seconds", 0);
                o.keep        = read<int>(node, "keep", 2);
                o.wall_limit  = read<real_t>(node, "wall_limit", 0);
                o.async       = read<bool>(node, "async", true);
                const std::string io = read_string(node, "io", "posix");
                if (io != "posix" && io != "mpiio") {
                    fprintf(stderr, "Playground: output.checkpoint.io: posix or mpiio, not %s\n", io.c_str());
                    return SFEM_FAILURE;
                }
                o.io = io == "mpiio" ? CheckpointOptions::MPIIO : CheckpointOptions::POSIX;
                if (o.every_steps < 0 || o.every_seconds < 0 || o.keep < 1 || o.wall_limit < 0) {
                    fprintf(stderr, "Playground: output.checkpoint: every_steps, every_seconds, wall_limit >= 0, keep >= 1\n");
                    return SFEM_FAILURE;
                }
                checkpointing = true;
            }

            stepper = std::make_unique<Stepper>(f, nonlinear, options);
            stepper->set_time_scheme(scheme);
            if (auto history = std::dynamic_pointer_cast<HistoryDependent>(material)) {
                stepper->add_history(history);
                // A Prony term slower than the run is stored as a remainder (PronyRelaxation).
                if (auto *relaxations = history->relaxation_state()) {
                    relaxations->set_default_remainder_horizon(run_length);
                    // An error budget on the history holds at the run's end.
                    relaxations->set_default_error_horizon(run_length);
                }
            }
            // A viscosity in the rate of C (neohookean_kelvin_voigt) reads the step's shift and the
            // scheme's past C, set at each step's start.
            if (has_multistep_strain_rate(*material, *mesh)) {
                if (!scheme || newmark) {
                    fprintf(stderr, "Playground: material %s reads the strain rate of a multistep scheme: regime dynamic, dynamics.scheme bdf2 or backward_euler\n", material->name());
                    return SFEM_FAILURE;
                }
                auto op = material;
                auto m  = mesh;
                stepper->add_step_start([op, m](const StepContext &context) { return set_multistep_strain_rate(*op, *context.scheme, *m); });
            }
            for (auto &set : time_dependent) stepper->add_time_dependent(set);
            for (auto &release : releases) stepper->add_release(release.first, release.second);
            if (build_predictor(config) != SFEM_SUCCESS) return SFEM_FAILURE;

            auto output = child(config.root(), "output");
            if (has(output, "path")) {
                const smesh::Path path(config.resolve(read_string(output, "path", "")));
                auto              fields = std::make_shared<FieldExport>(f, path, read<int>(output, "export_freq", 1));
                if (has(output, "export_dt")) {
                    const real_t export_dt = read<real_t>(output, "export_dt", 0);
                    if (!(export_dt > 0) || has(output, "export_freq")) {
                        fprintf(stderr, "Playground: output.export_dt is a positive time, in place of output.export_freq\n");
                        return SFEM_FAILURE;
                    }
                    fields->set_export_dt(export_dt);
                }
                if (mesh->comm()->size() > 1) {
                    // Written by rank 0 in the numbering of the mesh read there alone, as a serial run
                    // writes it.
                    auto node = child(config.root(), "mesh");
                    if (!has(node, "path")) {
                        fprintf(stderr, "Playground: a distributed run writes output for a mesh read from a path\n");
                        return SFEM_FAILURE;
                    }
                    std::shared_ptr<Mesh> serial;
                    if (mesh->comm()->rank() == 0) {
                        serial = Mesh::create_from_file(Communicator::self(),
                                                        smesh::Path(config.resolve(read_string(node, "path", ""))),
                                                        read_list<std::string>(node, "blocks", {}));
                        // Its peers are on their way to the gathers of gather_to.
                        if (!serial) SFEM_ERROR("Playground: rank 0 could not read the mesh for the output\n");
                    }
                    if (fields->gather_to(serial) != SFEM_SUCCESS) return SFEM_FAILURE;
                }
                // disp is always written; the rest only when named.
                for (const auto &name : read_list<std::string>(output, "fields", {})) {
                    if (name == "disp") continue;
                    if (name == "velocity" || name == "acceleration") {
                        const bool acceleration = name == "acceleration";
                        if (!scheme || (acceleration && !scheme->has_acceleration())) {
                            fprintf(stderr, "Playground: output field \"%s\" needs a dynamic regime whose scheme carries it\n", name.c_str());
                            return SFEM_FAILURE;
                        }
                        if (acceleration) {
                            auto velocity = create_buffer<real_t>(fs->n_dofs(), es);
                            fields->add_field(name, [velocity](const StepRecord &record, real_t *const out) {
                                record.scheme->carried_state(velocity->data(), out);
                                return SFEM_SUCCESS;
                            });
                        } else {
                            fields->add_field(name, [](const StepRecord &record, real_t *const out) {
                                record.scheme->carried_state(out, nullptr);
                                return SFEM_SUCCESS;
                            });
                        }
                    } else if (name == "material_reaction") {
                        auto op   = material;
                        auto blas = sfem::blas<real_t>(es);
                        auto n    = fs->n_dofs();
                        fields->add_field(name, [op, blas, n](const StepRecord &record, real_t *const out) {
                            blas->zeros(n, out);
                            return op->gradient(record.x, out);
                        });
                    } else if (auto it = std::find_if(contact.fields.begin(),
                                                      contact.fields.end(),
                                                      [&name](const auto &field) { return field.first == name; });
                               it != contact.fields.end()) {
                        fields->add_field(name, it->second);
                    } else {
                        fprintf(stderr,
                                "Playground: unknown output field \"%s\" (disp, always written; velocity, acceleration in a dynamic "
                                "regime; material_reaction; gap, contact_force with a contact backend)\n",
                                name.c_str());
                        return SFEM_FAILURE;
                    }
                }
                stepper->add_observer(fields);
                // The obstacle: contour sdf/sdf.xdmf at 0. Rank 0 alone writes it, so a failure there
                // is reported, not returned.
                if (contact.write_geometry) contact.write_geometry(path);

                if (read<bool>(output, "quantities", false) && mesh->comm()->size() > 1) {
                    fprintf(stderr, "Playground: output.quantities is written on one rank\n");
                    return SFEM_FAILURE;
                }
                if (read<bool>(output, "quantities", false)) {
                    stepper->add_observer(std::make_shared<Quantities>(f, material, host_dirichlet, path));
                }
                if (has(output, "history_snapshots")) {
                    auto snapshots   = child(output, "history_snapshots");
                    auto dependent   = std::dynamic_pointer_cast<HistoryDependent>(material);
                    auto relaxations = dependent ? dependent->relaxation_state() : nullptr;
                    if (!relaxations || mesh->comm()->size() > 1) {
                        fprintf(stderr, "Playground: output.history_snapshots needs a material with a Prony series, on one rank\n");
                        return SFEM_FAILURE;
                    }
                    const smesh::Path dir = has(snapshots, "path") ? smesh::Path(config.resolve(read_string(snapshots, "path", "")))
                                                                   : path / "history";
                    stepper->add_observer(create_history_snapshots(*relaxations, read_list<real_t>(snapshots, "times", {}), dir, es));
                }
            } else if (has(output, "fields") || has(output, "quantities")) {
                fprintf(stderr, "Playground: output.fields and output.quantities need output.path\n");
                return SFEM_FAILURE;
            }

            const std::string csv = has(output, "history_csv") ? config.resolve(read_string(output, "history_csv", "")) : "";
            // One line per step whatever the Newton verbosity, which is about its iterations.
            // Written and printed by rank 0; every rank samples the probes, which reduce over them.
            const bool root    = mesh->comm()->rank() == 0;
            auto       history = std::make_shared<StepHistory>(root ? csv : "", root);
            if (has(output, "probes")) {
                auto rates = create_carried_rates(f);
                for (auto p : output["probes"].children()) {
                    const auto             type = read_string(p, "type", "");
                    std::shared_ptr<Probe> probe;
                    if (type == "control_point") {
                        probe = create_control_point_probe(f, read_list<real_t>(p, "at", {}), read<bool>(p, "rates", scheme != nullptr), rates);
                    } else if (type == "torque") {
                        const int which = read<int>(p, "constraint", 0);
                        if (which < 0 || which >= (int)rotations.size()) {
                            fprintf(stderr, "Playground: a torque probe needs constraint, the index of a rotation in constraints\n");
                            return SFEM_FAILURE;
                        }
                        if (es != EXECUTION_SPACE_HOST) {
                            fprintf(stderr, "Playground: the torque probe is host only\n");
                            return SFEM_FAILURE;
                        }
                        probe = create_torque_probe(f, rotations[which], material);
                    } else if (type == "prony") {
                        auto dependent   = std::dynamic_pointer_cast<HistoryDependent>(material);
                        auto relaxations = dependent ? dependent->relaxation_state() : nullptr;
                        if (!relaxations) {
                            fprintf(stderr, "Playground: a prony probe needs a material with a Prony series\n");
                            return SFEM_FAILURE;
                        }
                        probe = create_prony_probe(*relaxations, mesh->comm());
                    } else if (type == "memory") {
                        // What the solve keeps between steps: the step's tangent and vectors first
                        // (buffers they share with the space are theirs), then the scheme's state,
                        // then the mesh, the graphs and the cached geometry.
                        probe = create_memory_probe(mesh->comm(), [this](MemoryLedger &ledger) {
                            if (contact.account) contact.account(ledger);
                            if (newton) newton->account(ledger);
                            if (scheme) scheme->account(ledger);
                            f->account(ledger);
                        });
                    } else if (type == "timing") {
                        probe = create_timing_probe();
                    } else if (type == "contact" && contact.probe) {
                        probe = contact.probe();
                    } else {
                        fprintf(stderr, "Playground: unknown probe \"%s\" (control_point, torque, prony, memory, timing; contact with a contact backend)\n", type.c_str());
                        return SFEM_FAILURE;
                    }
                    history->add_probe(has(p, "name") ? create_named_probe(read_string(p, "name", ""), probe) : probe);
                }
            }
            stepper->add_observer(history);
            return SFEM_SUCCESS;
        }

        std::vector<std::function<int(const real_t)>> time_dependent;
        size_t                                        n_conditions{0};  ///< the first ones, all but the contact's
    };

    Playground::Playground() : impl_(std::make_unique<Impl>()) {}
    Playground::~Playground() = default;

    std::unique_ptr<Playground> Playground::create(const std::shared_ptr<Communicator> &comm, const ElasticityCase &config) {
        SFEM_TRACE_SCOPE("Playground::create");

        // A case this rank could not set up: on one rank nothing is returned. Across ranks so too
        // for the case's own settings, read before the mesh: every rank reads the same case and
        // fails at the same point. From the mesh on a failure can be this rank's alone, its peers
        // in the set-up's collectives past where it stopped: the job stops.
        bool past_settings = false;
        auto built         = build(comm, config, past_settings);
        if (!built && past_settings && comm->size() > 1) SFEM_ERROR("Playground: rank %d could not set up the case\n", comm->rank());
        return built;
    }

    std::unique_ptr<Playground> Playground::build(const std::shared_ptr<Communicator> &comm,
                                                  const ElasticityCase                &config,
                                                  bool                                &past_settings) {
        std::unique_ptr<Playground> ret(new Playground());
        auto                       &impl = *ret->impl_;
        auto                        root = config.root();
        if (read_log_levels(root) != SFEM_SUCCESS) return nullptr;

        const auto es = read_string(root, "execution_space", "host");
        if (es == "host") {
            impl.es = EXECUTION_SPACE_HOST;
        } else if (es == "device") {
#ifdef SFEM_ENABLE_CUDA
            impl.es = EXECUTION_SPACE_DEVICE;
#else
            fprintf(stderr, "Playground: execution_space device needs a CUDA build\n");
            return nullptr;
#endif
        } else {
            fprintf(stderr, "Playground: unknown execution_space \"%s\" (host, device)\n", es.c_str());
            return nullptr;
        }

        // NCCL within a node (smesh::DeviceCommunicator), its set-up beside the rest of this one.
        if (read<bool>(root, "nccl", false)) {
            if (impl.es != EXECUTION_SPACE_DEVICE) {
                fprintf(stderr, "Playground: nccl needs execution_space device\n");
                return nullptr;
            }
#ifdef SMESH_ENABLE_NCCL
            if (comm->size() > 1) comm->enable_device();
#else
            fprintf(stderr, "Playground: nccl needs a build with NCCL (SFEM_ENABLE_NCCL, NCCL_HOME)\n");
            return nullptr;
#endif
        }

        const auto regime = read_string(root, "regime", "steady");
        if (regime != "steady" && regime != "quasi_static" && regime != "dynamic") {
            fprintf(stderr, "Playground: unknown regime \"%s\" (steady, quasi_static, dynamic)\n", regime.c_str());
            return nullptr;
        }

        past_settings = true;
        if (impl.build_mesh(comm, config) != SFEM_SUCCESS) return nullptr;
        if (impl.build_function(config) != SFEM_SUCCESS) return nullptr;
        if (impl.build_constraints(config) != SFEM_SUCCESS) return nullptr;
        if (impl.build_fields(config) != SFEM_SUCCESS) return nullptr;
        if (impl.build_scheme(config, regime) != SFEM_SUCCESS) return nullptr;
        if (impl.read_solver_options(config) != SFEM_SUCCESS) return nullptr;
        impl.n_conditions = impl.time_dependent.size();
        if (impl.build_contact(config, regime) != SFEM_SUCCESS) return nullptr;
        if (impl.attach_scheme() != SFEM_SUCCESS) return nullptr;
        if (impl.build_solver() != SFEM_SUCCESS) return nullptr;
        if (impl.build_stepper(config, regime) != SFEM_SUCCESS) return nullptr;

        impl.x = create_buffer<real_t>(impl.fs->n_dofs(), impl.es);
        if (impl.initial_conditions(config) != SFEM_SUCCESS) return nullptr;
        // The checkpoint writer after every other observer (CheckpointWriter); a restart reads the
        // state the checkpoint carries, observers' included, over what the initial conditions set.
        if (impl.checkpointing) impl.stepper->add_observer(std::make_shared<Impl::CheckpointWriter>(impl));
        if (impl.restart) {
            if (impl.read_state(*impl.restart) != SFEM_SUCCESS) return nullptr;
            impl.restart.reset();
            impl.restarted = true;
        }
        if (impl.newmark && !impl.restarted && impl.start_newmark(config) != SFEM_SUCCESS) return nullptr;
        // The contact's start (node_sdf: the penetration to release), not on a restart: the
        // checkpoint carries it (NodeObstacleStep).
        if (impl.contact.start && !impl.restarted && impl.contact.start(impl.x->data()) != SFEM_SUCCESS) return nullptr;
        // The problem size, whatever the Newton verbosity: a timing is read against it. Over the
        // ranks, the owned elements and dofs.
        ptrdiff_t n_elements = impl.mesh->n_elements(), n_dofs = impl.fs->n_dofs();
        if (comm->size() > 1) {
            n_elements = comm->sum(impl.mesh->distributed()->n_elements_owned());
            n_dofs     = comm->sum(impl.fs->n_dofs_owned());
        }
        if (comm->rank() == 0 && log_enabled(LOG_SETUP, LOG_NORMAL)) {
            log_printf(LOG_SETUP,
                          LOG_NORMAL,
                          LOG_SUMMARY,
                          "Playground: %s, %s, %td elements, %td dofs, %d steps of %g%s",
                          regime.c_str(),
                          impl.material->name(),
                          n_elements,
                          n_dofs,
                          impl.stepper->options().steps,
                          (double)impl.stepper->options().dt,
                          comm->size() > 1 ? (", " + std::to_string(comm->size()) + " ranks").c_str() : "");
        }
        return ret;
    }

    int Playground::run() { return impl_->stepper->run(impl_->x->data()); }

    int Playground::write_checkpoint(const smesh::Path &dir) const {
        auto             &impl = *impl_;
        CheckpointOptions o;
        o.path  = dir;
        o.async = false;
        o.keep  = 1 << 30;
        auto c  = Checkpoint::create(impl.mesh->comm(), o, impl.stepper->step(), impl.stepper->t());
        if (!c) return SFEM_FAILURE;
        int err = impl.write_state(*c) != SFEM_SUCCESS;
        if (impl.mesh->comm()->size() > 1) err = impl.mesh->comm()->max(err);
        if (err || c->write() != SFEM_SUCCESS) return SFEM_FAILURE;
        return c->finish();
    }

    std::shared_ptr<Function>   Playground::function() const { return impl_->f; }
    std::shared_ptr<Op>         Playground::material() const { return impl_->material; }
    std::shared_ptr<TimeScheme> Playground::scheme() const { return impl_->scheme; }
    NewtonSolver               &Playground::newton() { return *impl_->newton; }
    Stepper                    &Playground::stepper() { return *impl_->stepper; }
    SharedBuffer<real_t>        Playground::solution() const { return impl_->x; }

}  // namespace sfem

#endif  // SFEM_ENABLE_RYAML
