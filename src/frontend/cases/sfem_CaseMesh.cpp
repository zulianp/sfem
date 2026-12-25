#include "sfem_CaseMesh.hpp"

#ifdef SFEM_ENABLE_RYAML

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "sfem_CaseFile.hpp"
#include "sfem_CaseRead.hpp"
#include "smesh_mesh.hpp"
#include "smesh_mesh_reorder.hpp"
#include "smesh_semistructured.hpp"
#include "smesh_sideset.hpp"

namespace sfem {

    using namespace case_read;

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

    int CaseMesh::read_mesh(const std::shared_ptr<Communicator> &comm, const CaseFile &config) {
        lookup.base_dir   = config.base_dir();
        auto       node   = child(config.root(), "mesh");
        const auto blocks = read_list<std::string>(node, "blocks", {});
        if (has(node, "path")) {
            mesh = Mesh::create_from_file(comm, smesh::Path(config.resolve(read_string(node, "path", ""))), blocks);
        } else if (!blocks.empty()) {
            fprintf(stderr, "mesh: mesh.blocks selects blocks of a mesh read from a path\n");
            return SFEM_FAILURE;
        } else if (has(node, "box")) {
            auto box = node["box"];
            auto n   = read_list<ptrdiff_t>(box, "n", {1, 1, 1});
            auto lo  = read_list<real_t>(box, "min", {0, 0, 0});
            auto hi  = read_list<real_t>(box, "max", {1, 1, 1});
            if (n.size() != 3 || lo.size() != 3 || hi.size() != 3) {
                fprintf(stderr, "mesh: mesh.box needs three entries in n, min and max\n");
                return SFEM_FAILURE;
            }
            const auto type         = read_string(box, "type", "HEX8");
            const bool checkerboard = read<bool>(box, "checkerboard", false);
            if ((type != "HEX8" && type != "TET4") || (checkerboard && type != "HEX8")) {
                fprintf(stderr, "mesh: mesh.box.type is HEX8 or TET4, and HEX8 for a checkerboard (got %s)\n", type.c_str());
                return SFEM_FAILURE;
            }
            if (checkerboard) {
                mesh = Mesh::create_hex8_checkerboard_cube(comm, n[0], n[1], n[2], lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]);
            } else {
                mesh = Mesh::create_cube(
                        comm, smesh::type_from_string(type.c_str()), n[0], n[1], n[2], lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]);
            }
        } else {
            fprintf(stderr, "mesh: mesh needs a path or a box\n");
            return SFEM_FAILURE;
        }
        if (!mesh) return SFEM_FAILURE;

        const auto reorder = read_string(node, "reorder", "none");
        if (reorder != "none") {
            // The nodes keep their numbers on disk in node_mapping, which moves with them. The elements have
            // no such thing: a sideset from a file is refused (below and in keeps_file_numbers).
            if (comm->size() == 1) FunctionSpace::number_nodes_as_in_file(*mesh);
            smesh::SFC sfc(reorder);
            reordered = true;
            if (sfc.reorder(*mesh) != SFEM_SUCCESS) return SFEM_FAILURE;
        }
        const int level  = read<int>(node, "semistructured_level", 0);
        selected_blocks  = !blocks.empty();
        if (comm->size() > 1 && ((level > 0 && !semistructured_distributed) || read<bool>(node, "promote_to_p2", false))) {
            fprintf(stderr, "mesh: %s on one rank\n", semistructured_distributed ? "mesh.promote_to_p2 runs" : "mesh.semistructured_level and mesh.promote_to_p2 run");
            return SFEM_FAILURE;
        }
        if (read<bool>(node, "promote_to_p2", false)) {
            if (level > 0) {
                fprintf(stderr, "mesh: mesh.promote_to_p2 and mesh.semistructured_level exclude each other\n");
                return SFEM_FAILURE;
            }
            mesh     = smesh::promote_to(smesh::TET10, mesh);
            promoted = true;
            refined  = true;
        } else if (level > 0) {
            mesh    = smesh::to_semistructured(level, mesh, true, false);
            refined = true;
        }
        packed                = read<bool>(node, "packed", true);
        renumber              = read<bool>(node, "renumber", true);
        const auto basis_name = read_string(node, "basis", "micro");
        if (basis_name != "micro" && basis_name != "high_order") {
            fprintf(stderr, "mesh: unknown mesh.basis \"%s\" (micro or high_order)\n", basis_name.c_str());
            return SFEM_FAILURE;
        }
        basis = basis_name == "micro" ? FunctionSpace::SemiStructuredBasis::MICRO
                                      : FunctionSpace::SemiStructuredBasis::HIGH_ORDER;

        if (!has(node, "sidesets")) return SFEM_SUCCESS;

        const Box bbox = bounding_box(mesh);
        for (auto s : node["sidesets"].children()) {
            const std::string name = read_string(s, "name", "");
            if (name.empty()) {
                fprintf(stderr, "mesh: every sideset needs a name\n");
                return SFEM_FAILURE;
            }

            if (has(s, "file")) {
                if (reordered) {
                    fprintf(stderr,
                            "mesh: the file of sideset %s names its faces by the elements' numbers in the mesh file, which "
                            "mesh.reorder does not keep; use a plane\n",
                            name.c_str());
                    return SFEM_FAILURE;
                }
                auto sideset = read_sideset(mesh, config.resolve(read_string(s, "file", "")));
                if (!sideset) return SFEM_FAILURE;
                lookup.named[name] = {sideset};
            } else if (has(s, "plane")) {
                auto       plane = s["plane"];
                const int  axis  = axis_of(read_string(plane, "axis", ""));
                const auto at    = read_string(plane, "at", "");
                if (axis < 0 || at.empty()) {
                    fprintf(stderr, "mesh: sideset %s: plane needs an axis (x, y, z) and at (min, max, a value)\n", name.c_str());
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
                        fprintf(stderr, "mesh: sideset %s: no block %s (%s)\n", name.c_str(), blocks[0].c_str(), names.c_str());
                        return SFEM_FAILURE;
                    }
                }

                // Only the faces within `radius` of `center` in the plane (by their barycentre): a
                // disc of it.
                const auto   center = read_list<real_t>(plane, "center", {});
                const real_t radius = read<real_t>(plane, "radius", 0);
                if (has(plane, "center") != has(plane, "radius") ||
                    (has(plane, "center") && (center.size() != 3 || radius <= 0))) {
                    fprintf(stderr,
                            "mesh: sideset %s: a disc of the plane needs a center [x, y, z] and a positive radius\n",
                            name.c_str());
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
                fprintf(stderr, "mesh: sideset %s needs a plane or a file\n", name.c_str());
                return SFEM_FAILURE;
            }

            if (lookup.named[name].empty()) {
                fprintf(stderr, "mesh: sideset %s is empty\n", name.c_str());
                return SFEM_FAILURE;
            }
        }
        return SFEM_SUCCESS;
    }

    std::shared_ptr<FunctionSpace> CaseMesh::create_space(const int n_components) const {
        std::shared_ptr<FunctionSpace> fs;
        // The micro elements of a semi-structured mesh have no packs, and the packs' numbering would scatter
        // the nodes of the coarser levels, which come first: each level would be as large as the finest.
        const bool micro = basis == FunctionSpace::SemiStructuredBasis::MICRO && smesh::is_semistructured_type(mesh->element_type(0));
        const bool packs = packed && !micro;
        if (packs && !renumber) {
            // Packed in the numbering on disk, for cases that bring per-node data of their own.
            auto packed_mesh = FunctionSpace::PackedMesh::create(mesh, {}, false);
            if (!packed_mesh) return nullptr;
            // The kernels index the state by the packs' numbering, the mesh keeps its own,
            // and nothing translates between them: that holds only where the packing keeps
            // every node where it is.
            const idx_t *const map = packed_mesh->node_map()->data();
            for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) {
                if (map[i] != (idx_t)i) {
                    fprintf(stderr,
                            "mesh: packing reorders this mesh's nodes, which mesh.renumber: false forbids; "
                            "use mesh.renumber: true (written fields keep their file ids in node_mapping) or "
                            "mesh.packed: false\n");
                    return nullptr;
                }
            }
            fs = FunctionSpace::create(packed_mesh, n_components);
        } else {
            fs = FunctionSpace::create(mesh, n_components);
            if (packs && fs->initialize_packed_mesh() != SFEM_SUCCESS) return nullptr;
        }
        fs->set_semi_structured_basis(basis);
        return fs;
    }

    bool CaseMesh::keeps_file_numbers(const ryml::ConstNodeRef &conditions) const {
        const bool nodes_keep_theirs = !(refined && (reordered || selected_blocks));
        if (!reordered && nodes_keep_theirs) return true;
        for (auto c : conditions.children()) {
            const auto type = read_string(c, "type", "");
            if (type == "sideset" || type == "pressure") {
                if (!reordered || read_string(c, "format", "") == "name") continue;
                fprintf(stderr,
                        "mesh: a condition's own sideset names its faces by the elements' numbers in the mesh file, which "
                        "mesh.reorder does not keep; use a plane of mesh.sidesets\n");
                return false;
            }
            if (nodes_keep_theirs) continue;
            fprintf(stderr,
                    "mesh: a list of nodes names them by their numbers in the mesh file, which %s with "
                    "mesh.semistructured_level or mesh.promote_to_p2 does not keep; use a sideset\n",
                    reordered ? "mesh.reorder" : "mesh.blocks");
            return false;
        }
        return true;
    }

    int CaseMesh::read_block_values(const ryml::ConstNodeRef      &node,
                                    const char *const              path,
                                    const char *const              key,
                                    std::map<std::string, real_t> &values) const {
        if (!has(node, "blocks")) return SFEM_SUCCESS;
        for (auto entry : node["blocks"].children()) {
            const auto name = read_string(entry, "name", "");
            if (!mesh->find_block(name) || !has(entry, key)) {
                fprintf(stderr,
                        "mesh: %s.blocks needs the name of a block of the mesh and its %s (got \"%s\")\n",
                        path,
                        key,
                        name.c_str());
                return SFEM_FAILURE;
            }
            values[name] = read<real_t>(entry, key, 1);
        }
        return SFEM_SUCCESS;
    }

    ryml::ConstNodeRef CaseMesh::material_of_every_block(const ryml::ConstNodeRef &material, ryml::Tree &completed) const {
        if (!has(material, "blocks")) return material;
        if (!material["blocks"].is_seq()) {
            fprintf(stderr, "mesh: material.blocks is a list of {name, <parameters>}\n");
            return {};
        }

        // Parameters: what is neither a name nor an option of the operator.
        const auto gives_values = [](const ryml::ConstNodeRef &node) {
            for (auto entry : node.children()) {
                const auto  k = entry.key();
                std::string key(k.str, k.len);
                std::transform(key.begin(), key.end(), key.begin(), [](const unsigned char c) { return std::tolower(c); });
                if (key != "name" && key != "type" && key != "blocks" && key.find("assume_affine") == std::string::npos)
                    return true;
            }
            return false;
        };

        for (auto entry : material["blocks"].children()) {
            const auto name = read_string(entry, "name", "");
            if (mesh->find_block(name)) continue;
            fprintf(stderr, "mesh: material.blocks needs the names of blocks of the mesh (got \"%s\")\n", name.c_str());
            return {};
        }

        completed.clear();
        completed.set_map(completed.root_id());
        completed.merge_with(material.tree(), material.id(), completed.root_id());
        const auto blocks         = completed.find_child(completed.root_id(), "blocks");
        const bool default_values = gives_values(material);
        for (const auto &block : mesh->blocks()) {
            bool listed = false, own_values = false;
            for (auto entry : material["blocks"].children()) {
                if (read_string(entry, "name", "") != block->name()) continue;
                listed     = true;
                own_values = own_values || gives_values(entry);
            }
            if (!own_values && !default_values) {
                fprintf(stderr,
                        "mesh: material.blocks gives no values for the block \"%s\", and material none by default\n",
                        block->name().c_str());
                return {};
            }
            if (listed) continue;
            const auto entry = completed.append_child(blocks);
            completed.set_map(entry);
            const auto name = completed.append_child(entry);
            completed.set_key(name, "name");
            completed.set_val(name, completed.to_arena(ryml::to_csubstr(block->name())));
        }
        return completed.crootref();
    }

    int CaseMesh::read_serial_mesh(const CaseFile &config, std::shared_ptr<Mesh> &serial) const {
        auto node = child(config.root(), "mesh");
        if (!has(node, "path")) {
            fprintf(stderr, "mesh: a distributed run writes output for a mesh read from a path\n");
            return SFEM_FAILURE;
        }
        if (mesh->comm()->rank() == 0) {
            serial = Mesh::create_from_file(Communicator::self(),
                                            smesh::Path(config.resolve(read_string(node, "path", ""))),
                                            read_list<std::string>(node, "blocks", {}));
            // Its peers are on their way to the gathers of FieldExport::gather_to.
            if (!serial) SFEM_ERROR("mesh: rank 0 could not read the mesh for the output\n");
        }
        return SFEM_SUCCESS;
    }

}  // namespace sfem

#endif  // SFEM_ENABLE_RYAML
