#include "sfem_Playground.hpp"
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
#include "sfem_ContactStabilisedNewmarkScheme.hpp"
#include "sfem_Function.hpp"
#include "sfem_HistoryDependent.hpp"
#include "sfem_NewmarkScheme.hpp"
#include "sfem_NodeObstacleContact.hpp"
#include "sfem_ContactCommon.hpp"
#include "sfem_ContactConditions.hpp"
#include "sfem_Input.hpp"
#include "sfem_SSMGCStep.hpp"
#include "sfem_NodeObstacleStep.hpp"
#include "sfem_ObstacleShape.hpp"
#include "sfem_MemoryLedger.hpp"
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

    namespace {
        std::string as_string(const ryml::ConstNodeRef &node) {
            const auto v = node.val();
            return std::string(v.str, v.len);
        }

        template <typename T>
        T read(const ryml::ConstNodeRef &parent, const char *key, const T fallback) {
            if (!parent.readable() || !parent.has_child(ryml::to_csubstr(key))) return fallback;
            T value = fallback;
            parent[ryml::to_csubstr(key)].load(&value);
            return value;
        }

        std::string read_string(const ryml::ConstNodeRef &parent, const char *key, const std::string &fallback) {
            if (!parent.readable() || !parent.has_child(ryml::to_csubstr(key))) return fallback;
            return as_string(parent[ryml::to_csubstr(key)]);
        }

        template <typename T>
        std::vector<T> read_list(const ryml::ConstNodeRef &parent, const char *key, const std::vector<T> &fallback) {
            if (!parent.readable() || !parent.has_child(ryml::to_csubstr(key))) return fallback;
            std::vector<T> values;
            for (auto item : parent[ryml::to_csubstr(key)].children()) {
                T v{};
                item.load(&v);
                values.push_back(v);
            }
            return values;
        }

        bool has(const ryml::ConstNodeRef &parent, const char *key) {
            return parent.readable() && parent.has_child(ryml::to_csubstr(key));
        }

        /// The child, or an empty node that every reader here treats as absent. Indexing a
        /// missing key and then indexing below it is undefined in ryml.
        ryml::ConstNodeRef child(const ryml::ConstNodeRef &parent, const char *key) {
            return has(parent, key) ? parent[ryml::to_csubstr(key)] : ryml::ConstNodeRef();
        }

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

        int axis_of(const std::string &name) {
            if (name == "x" || name == "0") return 0;
            if (name == "y" || name == "1") return 1;
            if (name == "z" || name == "2") return 2;
            return -1;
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
        std::shared_ptr<NodeObstacleContact>               contact;
        /// The obstacle of the ssmgc back-end, and its step (built with the scheme it serves).
        std::shared_ptr<ContactConditions>                 ssmgc_contact;
        std::shared_ptr<SSMGCStep>                         ssmgc_step;
        /// Whichever back-end there is, as the contact-stabilised scheme reads it.
        std::shared_ptr<ContactStabilisedNewmarkScheme::Contact> obstacle;
        std::shared_ptr<smesh::Grid<geom_t>>               obstacle_sdf;
        /// node_sdf: every grid of obstacle.sdf (a list is their union), obstacle_sdf the first.
        std::vector<std::shared_ptr<smesh::Grid<geom_t>>>  obstacle_sdfs;
        // The obstacle's grid whole, on one rank, for the output: a distributed run's ranks each
        // hold a part of it.
        std::function<std::shared_ptr<smesh::Grid<geom_t>>()> whole_obstacle_sdf;
        std::shared_ptr<NewmarkScheme>                     newmark;
        real_t                                             extent{0};
        /// obstacle.release: the penetration of the start is captured once it is set.
        bool                                               release_from_start{false};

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
                const real_t density = read<real_t>(bf, "density", 1);
                auto         g       = read_list<real_t>(bf, "g", {});
                if ((int)g.size() != fs->block_size()) {
                    fprintf(stderr, "Playground: loads.body_force.g needs %d components\n", fs->block_size());
                    return SFEM_FAILURE;
                }
                for (const auto &block : mesh->blocks()) {
                    op->set_value_in_block(block->name(), "density", density);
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
            SharedBuffer<idx_t> file_ids = mesh->node_mapping();
            if (mesh->comm()->size() > 1) {
                auto ids = mesh->distributed()->node_mapping();
                if (!ids || (ptrdiff_t)ids->size() < mesh->n_nodes()) {
                    fprintf(stderr, "Playground: initial_conditions need the file id of every node of a distributed mesh\n");
                    return SFEM_FAILURE;
                }
                file_ids = create_host_buffer<idx_t>(mesh->n_nodes());
                std::copy(ids->data(), ids->data() + mesh->n_nodes(), file_ids->data());
            }
            const idx_t *const file_nodes = file_ids && (ptrdiff_t)file_ids->size() == mesh->n_nodes() ? file_ids->data() : nullptr;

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
                // Newmark starts from it; without one it starts from rest, a = 0.
                if (!acceleration) {
                    fprintf(stderr, "Playground: an initial acceleration needs a Newmark scheme\n");
                    return SFEM_FAILURE;
                }
                if (read_into(node["acceleration"], acceleration->data()) != SFEM_SUCCESS) return SFEM_FAILURE;
            }
            return SFEM_SUCCESS;
        }

        /// The rigid obstacle and the contact of the body's nodes with it.
        int build_obstacle(const ElasticityCase &config, const std::string &regime) {
            auto node = child(config.root(), "obstacle");
            if (!node.readable()) return SFEM_SUCCESS;

            const auto backend = read_string(node, "backend", "node_sdf");
            if (backend != "node_sdf" && backend != "ssmgc") {
                fprintf(stderr, "Playground: unknown obstacle backend \"%s\" (node_sdf, ssmgc)\n", backend.c_str());
                return SFEM_FAILURE;
            }
            // Under inertia the obstacle takes Newmark, which it stabilises (ContactStabilisedNewmarkScheme),
            // or, node_sdf, BDF2, whose velocity is the displacements' and carries no reaction; node_sdf
            // also solves steady and quasi-static contact.
            const auto scheme_type = read_string(child(config.root(), "dynamics"), "scheme", "newmark");
            const bool dynamics_ok = scheme_type == "newmark" || (scheme_type == "bdf2" && backend == "node_sdf");
            if (regime == "dynamic" ? !dynamics_ok : backend == "ssmgc") {
                fprintf(stderr,
                        "Playground: the obstacle needs regime dynamic with the newmark scheme (node_sdf also bdf2, "
                        "steady or quasi_static)\n");
                return SFEM_FAILURE;
            }
            if (backend == "ssmgc" && fs->mesh()->comm()->size() > 1) {
                fprintf(stderr, "Playground: the ssmgc obstacle runs on one rank\n");
                return SFEM_FAILURE;
            }
            if (backend == "ssmgc" && !fs->micro_elements()) {
                fprintf(stderr, "Playground: the ssmgc obstacle needs a refined mesh (mesh.refine >= 2) with the micro basis\n");
                return SFEM_FAILURE;
            }

            auto      m   = fs->mesh();
            const int dir = axis_of(read_string(node, "direction", "z"));
            if (dir < 0 || m->spatial_dimension() != 3) {
                fprintf(stderr, "Playground: obstacle.direction must be x, y or z of a three-dimensional mesh\n");
                return SFEM_FAILURE;
            }

            const Box bbox = bounding_box(m);
            real_t    lo[3], hi[3];
            for (int d = 0; d < 3; ++d) {
                lo[d]  = bbox.lo[d];
                hi[d]  = bbox.hi[d];
                extent = std::max(extent, hi[d] - lo[d]);
            }

            if (has(node, "sdf")) {
                // One grid, {file: ...}, or several, [{file: ...}, ...]: their union, each contact node
                // against the nearest (UnionObstacle), e.g. a fine grid around small features and a
                // coarse one around large ones. The output shows the first.
                auto                     s = child(node, "sdf");
                std::vector<std::string> files;
                if (s.is_seq()) {
                    for (auto item : s.children()) files.push_back(config.resolve(read_string(item, "file", "")));
                } else {
                    files.push_back(config.resolve(read_string(s, "file", "")));
                }
                if (files.size() > 1 && backend != "node_sdf") {
                    fprintf(stderr, "Playground: several obstacle.sdf grids are node_sdf's\n");
                    return SFEM_FAILURE;
                }
                for (const auto &file : files) {
                    auto grid = smesh::Grid<geom_t>::create_from_file(m->comm(), file);
                    if (!grid) return SFEM_FAILURE;
                    obstacle_sdfs.push_back(grid);
                }
                const auto file    = files[0];
                obstacle_sdf       = obstacle_sdfs[0];
                whole_obstacle_sdf = [file]() { return smesh::Grid<geom_t>::create_from_file(Communicator::self(), file); };
            } else {
                auto          s = child(node, "shape");
                ObstacleShape shape;
                const auto    type = read_string(s, "type", "hemisphere");
                if (type == "plane") {
                    shape.type = ObstacleShape::Type::PLANE;
                } else if (type == "slope") {
                    shape.type = ObstacleShape::Type::SLOPE;
                } else if (type == "staircase") {
                    shape.type = ObstacleShape::Type::STAIRCASE;
                } else if (type == "hemisphere") {
                    shape.type = ObstacleShape::Type::HEMISPHERE;
                } else {
                    fprintf(stderr, "Playground: unknown obstacle shape \"%s\" (plane, slope, staircase, hemisphere)\n", type.c_str());
                    return SFEM_FAILURE;
                }
                shape.dir        = dir;
                shape.plane      = read<real_t>(s, "plane", shape.plane);
                shape.slope      = read<real_t>(s, "slope", shape.slope);
                shape.slope_axis = has(s, "slope_axis") ? axis_of(read_string(s, "slope_axis", "")) : -1;
                shape.step_width = read<real_t>(s, "step_width", shape.step_width);
                shape.step_drop  = read<real_t>(s, "step_drop", shape.step_drop);
                shape.radius     = read<real_t>(s, "radius", shape.radius);
                shape.fillet     = read<real_t>(s, "fillet", shape.fillet);
                shape.grid_cells = read<int>(s, "grid_cells", shape.grid_cells);
                if (has(s, "center")) {
                    auto center = read_list<real_t>(s, "center", {});
                    if (center.size() != 3) {
                        fprintf(stderr, "Playground: obstacle.shape.center needs three coordinates\n");
                        return SFEM_FAILURE;
                    }
                    shape.has_center = true;
                    std::copy(center.begin(), center.end(), shape.center);
                }
                obstacle_sdf       = create_obstacle_sdf(m->comm(), shape, lo, hi);
                whole_obstacle_sdf = [shape, lo, hi]() { return create_obstacle_sdf(Communicator::self(), shape, lo, hi); };
            }
            if (!obstacle_sdf) return SFEM_FAILURE;
            if (obstacle_sdfs.empty()) obstacle_sdfs.push_back(obstacle_sdf);

            // Every node of the body's surface by default: a free body can touch with any face.
            const auto which = read_string(node, "nodes", "skin");
            if (backend == "ssmgc" && (has(node, "shift") || has(node, "cutoff") || has(node, "release"))) {
                fprintf(stderr, "Playground: obstacle.shift, cutoff and release are node_sdf's\n");
                return SFEM_FAILURE;
            }
            if (backend == "ssmgc") {
                // SSMGC restricts the contact surface level by level: it takes sidesets.
                auto sidesets = which == "skin" ? smesh::skin_sidesets(m) : lookup.find(which);
                if (sidesets.empty()) {
                    fprintf(stderr, "Playground: obstacle.nodes is skin or a named sideset\n");
                    return SFEM_FAILURE;
                }
                ssmgc_contact = ContactConditions::create(fs, obstacle_sdf, sidesets, es);
                if (!ssmgc_contact) return SFEM_FAILURE;
                // Over every rank, as node_sdf's below.
                const ptrdiff_t n_ssmgc = m->comm()->size() > 1 ? m->comm()->sum(ssmgc_contact->n_constrained_dofs())
                                                                : ssmgc_contact->n_constrained_dofs();
                if (n_ssmgc == 0) {
                    if (m->comm()->rank() == 0) fprintf(stderr, "Playground: the obstacle has no contact nodes\n");
                    return SFEM_FAILURE;
                }
                const auto gap = read_string(node, "gap", "nodal");
                if (gap != "nodal" && gap != "dual_weighted") {
                    fprintf(stderr, "Playground: unknown obstacle.gap \"%s\" (nodal, dual_weighted)\n", gap.c_str());
                    return SFEM_FAILURE;
                }
                ssmgc_contact->set_gap(gap == "nodal" ? ContactConditions::Gap::NODAL : ContactConditions::Gap::DUAL_WEIGHTED);
                if (log_enabled(LOG_SETUP, LOG_NORMAL)) {
                    log_printf(LOG_SETUP, LOG_NORMAL, LOG_SUMMARY, "Contact: %td nodes (ssmgc)", ssmgc_contact->n_constrained_dofs());
                }
                return SFEM_SUCCESS;
            }

            SharedBuffer<idx_t> nodes;
            if (which == "skin") {
                nodes = smesh::create_nodeset_from_sidesets(m, smesh::skin_sidesets(m));
            } else {
                auto sidesets = lookup.find(which);
                if (sidesets.empty() || (packed && renumber)) {
                    fprintf(stderr, "Playground: obstacle.nodes is skin or a named sideset of an unpacked or unrenumbered mesh\n");
                    return SFEM_FAILURE;
                }
                nodes = smesh::create_nodeset_from_sidesets(m, sidesets);
            }
            if (m->comm()->size() > 1) {
                // Each node by the rank that owns it: the others' copies are not constrained twice.
                const ptrdiff_t owned_nodes = fs->n_dofs_owned() / fs->block_size();
                std::vector<idx_t> owned;
                for (ptrdiff_t i = 0; i < (ptrdiff_t)nodes->size(); ++i) {
                    if (nodes->data()[i] < owned_nodes) owned.push_back(nodes->data()[i]);
                }
                nodes = create_host_buffer<idx_t>(owned.size());
                std::copy(owned.begin(), owned.end(), nodes->data());
            }
            contact  = std::make_shared<NodeObstacleContact>(
                    obstacle_sdfs, m->comm(), nodes, m->points(), fs->n_dofs(), fs->n_dofs_owned(), dir, es);
            obstacle = contact;
            // Over every rank: a rank may own none of the surface's nodes (many ranks, a thin body),
            // and returning on that rank alone leaves the others waiting in the solve's collectives.
            const ptrdiff_t n_contact = m->comm()->size() > 1 ? m->comm()->sum(contact->size()) : contact->size();
            if (n_contact == 0) {
                if (m->comm()->rank() == 0) fprintf(stderr, "Playground: the obstacle has no contact nodes\n");
                return SFEM_FAILURE;
            }
            contact->set_shift(read<real_t>(node, "shift", 0));
            contact->set_cutoff(read<real_t>(node, "cutoff", real_t(obstacle_unreachable)));
            if (has(node, "release")) {
                // A start inside the obstacle, let out of it as the profile goes from 0 to 1.
                LoadProfile release;
                if (LoadProfile::from_yaml(node["release"], release, config.base_dir()) != SFEM_SUCCESS) return SFEM_FAILURE;
                release_from_start = true;
                auto c             = contact;
                c->set_release(release.value(0));
                time_dependent.push_back([c, release](const real_t t) {
                    c->set_release(release.value(t));
                    return SFEM_SUCCESS;
                });
            }
            if (m->comm()->rank() == 0 && log_enabled(LOG_SETUP, LOG_NORMAL)) {
                log_printf(LOG_SETUP, LOG_NORMAL, LOG_SUMMARY, "Contact: %td nodes", n_contact);
            }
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
            const auto   mass    = read_string(dynamics, "mass", "lumped");
            if (mass != "lumped" && mass != "consistent") {
                fprintf(stderr, "Playground: unknown mass \"%s\" (lumped or consistent)\n", mass.c_str());
                return SFEM_FAILURE;
            }
            const bool consistent = mass == "consistent";
            // Backward Euler carries no inertia; the obstacle's step and its reaction are built on
            // the lumped mass.
            if (consistent && (type == "backward_euler" || contact || ssmgc_contact)) {
                fprintf(stderr, "Playground: the consistent mass needs Newmark or BDF2 and no obstacle\n");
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
                newmark->set_consistent_mass(consistent);
                if (newmark->initialize() != SFEM_SUCCESS) return SFEM_FAILURE;
                scheme        = newmark;
                this->newmark = newmark;
                // Plain Newmark carries the obstacle's reaction into the next predictor and chatters.
                if (ssmgc_contact) {
                    ssmgc_step = SSMGCStep::create(f, ssmgc_contact, newmark, SSMGCStepOptions{});
                    if (!ssmgc_step) return SFEM_FAILURE;
                    obstacle = ssmgc_step->contact();
                }
                if (obstacle) scheme = std::make_shared<ContactStabilisedNewmarkScheme>(newmark, obstacle);
            } else if (type == "bdf2") {
                auto bdf2 = std::make_shared<BDF2Scheme>(fs, es);
                bdf2->set_density(density);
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

            auto steppable = std::dynamic_pointer_cast<TimeSteppable>(material);
            if (!steppable) {
                fprintf(stderr, "Playground: material %s cannot hold a time scheme\n", material->name());
                return SFEM_FAILURE;
            }
            steppable->set_time_scheme(scheme);
            return SFEM_SUCCESS;
        }

        int build_solver(const ElasticityCase &config) {
            auto solver = child(config.root(), "solver");
            auto nn     = child(solver, "newton");
            auto ln     = child(solver, "linear");

            NewtonOptions newton_options;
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

            LinearSolverOptions linear;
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

            std::shared_ptr<LinearizedStep> step;
            if (contact) {
                NodeObstacleStepOptions obstacle;
                obstacle.atol = newton_options.atol;
                obstacle.rtol = newton_options.rtol;
                // Contact is resolved to this fraction of the mesh's size, or to obstacle.gap_tol (a
                // length).
                obstacle.gap_tol   = read<real_t>(child(config.root(), "obstacle"), "gap_tol", real_t(1e-10) * extent);
                auto qp            = child(child(config.root(), "obstacle"), "qp");
                obstacle.qp_max_it = read<int>(qp, "max_it", obstacle.qp_max_it);
                obstacle.qp_rtol   = read<real_t>(qp, "rtol", obstacle.qp_rtol);
                obstacle.qp_accept_capped = read<bool>(qp, "accept_capped", obstacle.qp_accept_capped);
                obstacle.qp_capped_projects = read<bool>(qp, "capped_projects", obstacle.qp_capped_projects);
                if (obstacle.qp_capped_projects && newton_options.tangent_projection != TangentProjection::ON_FAILURE &&
                    mesh->comm()->rank() == 0 && log_enabled(LOG_SETUP, LOG_NORMAL)) {
                    log_printf(LOG_SETUP,
                               LOG_NORMAL,
                               LOG_SUMMARY,
                               "Playground: obstacle.qp.capped_projects is ignored without solver.newton.tangent_projection: on_failure");
                }
                obstacle.curvature = read<bool>(child(config.root(), "obstacle"), "curvature", obstacle.curvature);
                // The step's tangent, in the format an unconstrained step's would take.
                obstacle.tangent.format        = linear.format;
                obstacle.tangent.inexact       = linear.inexact;
                obstacle.tangent.sell_encoding = linear.sell_encoding;
                obstacle.tangent.sell_inertia  = linear.sell_inertia;
                obstacle.tangent.storage_bytes = linear.storage_bytes;
                step               = NodeObstacleStep::create(f, contact, scheme, obstacle);
            } else if (ssmgc_step) {
                SSMGCStepOptions options;
                options.atol    = newton_options.atol;
                options.rtol    = newton_options.rtol;
                // A shifted-penalty solve meets the bound to its penalty's accuracy, not exactly as
                // node_sdf's QP does.
                options.gap_tol = read<real_t>(child(config.root(), "obstacle"), "gap_tol", real_t(1e-8) * extent);
                // The curvature term is the nodal gap's.
                const auto obstacle_node = child(config.root(), "obstacle");
                const bool nodal         = ssmgc_contact->gap() == ContactConditions::Gap::NODAL;
                options.curvature        = read<bool>(obstacle_node, "curvature", nodal);
                if (options.curvature && !nodal) {
                    fprintf(stderr, "Playground: obstacle.curvature needs obstacle.gap nodal\n");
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
                         (double)newton_options.rtol);
                // Newton re-linearises the obstacle at every iteration (SSMGCStep::solve updates it at
                // the iterate), so SSMGC solves that linearisation and does not re-sample the obstacle
                // between its own iterations: its convergence test would judge a linearisation it has
                // since moved away from.
                std::string text = std::string("enable_mixed_precision: false\nenable_nl_obstacle: 0\n") + tolerances;
                auto        keys = child(child(config.root(), "obstacle"), "ssmgc");
                if (keys.readable() && keys.is_map()) {
                    for (auto k : keys.children()) {
                        text += std::string(k.key().str, k.key().len) + ": " + std::string(k.val().str, k.val().len) + "\n";
                    }
                }
                auto input = std::make_shared<YAMLNoIndent>();
                if (input->parse(text) != SFEM_SUCCESS) return SFEM_FAILURE;
                options.input = input;
                ssmgc_step->set_options(options);
                step = ssmgc_step;
            } else {
                step = UnconstrainedStep::create(f, es, linear);
            }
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

        int build_stepper(const ElasticityCase &config, const std::string &regime) {
            auto           time = child(config.root(), "time");
            // The obstacle's force per unit of its reaction: in a Newmark step 2 beta of it, the force
            // on a body at rest on the obstacle (ContactStabilisedNewmarkScheme), half for the
            // trapezoidal rule; in a BDF2 or a static step the reaction.
            const real_t   contact_force_scale = regime == "dynamic" && newmark ? 2 * newmark->weight("beta") : real_t(1);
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
                }
            }
            for (auto &set : time_dependent) stepper->add_time_dependent(set);
            for (auto &release : releases) stepper->add_release(release.first, release.second);

            auto output = child(config.root(), "output");
            if (has(output, "path")) {
                const smesh::Path path(config.resolve(read_string(output, "path", "")));
                auto              fields = std::make_shared<FieldExport>(f, path, read<int>(output, "export_freq", 1));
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
                    } else if ((name == "gap" || name == "contact_force") && obstacle) {
                        auto c    = obstacle;
                        auto blas = sfem::blas<real_t>(es);
                        auto n    = fs->n_dofs();
                        if (name == "gap" && ssmgc_step) {
                            fields->add_field(name, [s = ssmgc_step](const StepRecord &record, real_t *const out) {
                                return s->gap_field(record.x, out);
                            });
                        } else if (name == "gap") {
                            fields->add_field(name, [c = contact](const StepRecord &record, real_t *const out) {
                                c->update(record.x);
                                c->gap_field(out);
                                return SFEM_SUCCESS;
                            });
                        } else {
                            fields->add_field(name, [c, blas, n, s = contact_force_scale](const StepRecord &record, real_t *const out) {
                                blas->zeros(n, out);
                                if (record.step == 0) return SFEM_SUCCESS;
                                c->reaction(out);
                                blas->scal(n, s, out);
                                return SFEM_SUCCESS;
                            });
                        }
                    } else {
                        fprintf(stderr,
                                "Playground: unknown output field \"%s\" (disp, always written; velocity, acceleration in a dynamic "
                                "regime; material_reaction; gap, contact_force with an obstacle)\n",
                                name.c_str());
                        return SFEM_FAILURE;
                    }
                }
                stepper->add_observer(fields);
                // The obstacle's grid: contour sdf/sdf.xdmf at 0. Rank 0 alone writes it, so a failure
                // there is reported, not returned.
                if (obstacle_sdf && mesh->comm()->rank() == 0) {
                    auto            whole = mesh->comm()->size() > 1 ? whole_obstacle_sdf() : obstacle_sdf;
                    std::error_code ec;
                    std::filesystem::create_directories((path / "sdf").to_string(), ec);
                    if (!whole || ec || whole->to_file(path / "sdf") != SMESH_SUCCESS) {
                        fprintf(stderr, "Playground: unable to write the obstacle's grid to %s\n", (path / "sdf").c_str());
                    }
                }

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
                            if (newton) newton->account(ledger);
                            if (scheme) scheme->account(ledger);
                            f->account(ledger);
                        });
                    } else if (type == "contact" && obstacle) {
                        std::function<real_t()> min_gap = [c = contact] { return c->min_gap(); };
                        if (ssmgc_step) min_gap = [s = ssmgc_step] { return s->min_gap(); };
                        probe = create_contact_probe([c = obstacle](real_t *const out) { c->reaction(out); },
                                                     min_gap,
                                                     fs->n_dofs(),
                                                     es,
                                                     real_t(1e-6) * extent,
                                                     contact_force_scale,
                                                     mesh->comm());
                    } else {
                        fprintf(stderr, "Playground: unknown probe \"%s\" (control_point, torque, prony, memory; contact with an obstacle)\n", type.c_str());
                        return SFEM_FAILURE;
                    }
                    history->add_probe(has(p, "name") ? create_named_probe(read_string(p, "name", ""), probe) : probe);
                }
            }
            stepper->add_observer(history);
            return SFEM_SUCCESS;
        }

        std::vector<std::function<int(const real_t)>> time_dependent;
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
        if (impl.build_obstacle(config, regime) != SFEM_SUCCESS) return nullptr;
        if (impl.build_scheme(config, regime) != SFEM_SUCCESS) return nullptr;
        if (impl.build_solver(config) != SFEM_SUCCESS) return nullptr;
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
        // A restart has the penetration still to release in its checkpoint (NodeObstacleStep).
        if (impl.release_from_start && !impl.restarted) impl.contact->capture_penetration(impl.x->data());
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
