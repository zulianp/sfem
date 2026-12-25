#ifndef SFEM_CASE_MESH_HPP
#define SFEM_CASE_MESH_HPP

#include <map>
#include <memory>
#include <string>

#include "sfem_CaseFile.hpp"
#include "sfem_FunctionSpace.hpp"
#include "sfem_SidesetLookup.hpp"
#include "sfem_aliases.hpp"

#ifdef SFEM_ENABLE_RYAML

namespace sfem {

    struct Box {
        real_t lo[3]{0, 0, 0};
        real_t hi[3]{0, 0, 0};
    };

    /// The mesh's bounding box, reduced across the threads. smesh's
    /// Mesh::compute_bounding_box updates one shared min and max from every thread of a
    /// parallel loop; at 72 threads it returns a different box from run to run (a hemisphere
    /// centred at x = 0.75 instead of 1, its radius 0.1875 instead of 0.25).
    Box bounding_box(const std::shared_ptr<Mesh> &mesh);

    /// The `mesh` section of a case (docs/playground/case-reference.md): the mesh, its named
    /// sidesets, and how a function space is laid out on it.
    struct CaseMesh {
        std::shared_ptr<Mesh>              mesh;
        SidesetLookup                      lookup;
        bool                               packed{true};
        bool                               renumber{true};
        FunctionSpace::SemiStructuredBasis basis{FunctionSpace::SemiStructuredBasis::MICRO};
        /// mesh.promote_to_p2: the promoted mesh has no file ids (node_mapping) for its nodes.
        bool promoted{false};
        bool refined{false};          ///< by mesh.semistructured_level or mesh.promote_to_p2
        bool reordered{false};        ///< by mesh.reorder
        bool selected_blocks{false};  ///< mesh.blocks
        /// Set before read_mesh by a problem whose output is written from every rank
        /// (FieldExport::write_from_every_rank): mesh.semistructured_level on several ranks.
        bool semistructured_distributed{false};

        /// The reason of a failure is on stderr.
        int read_mesh(const std::shared_ptr<Communicator> &comm, const CaseFile &config);

        /// A space of `n_components` values per node, packed as the case says; null on a failure.
        std::shared_ptr<FunctionSpace> create_space(const int n_components) const;

        /// Whether the nodes and the elements the conditions name by number, in lists and sidesets of their
        /// own, are still those of the mesh file. mesh.reorder does not keep the numbers of the elements. A
        /// refined mesh has its nodes first and in order: it keeps their numbers where these are those of the
        /// file, so not after mesh.blocks or mesh.reorder.
        bool keeps_file_numbers(const ryml::ConstNodeRef &conditions) const;

        /// The `blocks: [{name, <key>}]` of `node`, called `path` in the messages: the blocks whose
        /// value is not the common one.
        int read_block_values(const ryml::ConstNodeRef      &node,
                              const char *const              path,
                              const char *const              key,
                              std::map<std::string, real_t> &values) const;

        /// The case's `material` with every block of the mesh in its `blocks`: an operator acts on those alone. A
        /// block left out, or listed by its name only, takes the values of `material` itself, which has to give
        /// some then. The node is of `completed`, or `material` where that has no `blocks`; not readable on a
        /// failure.
        ryml::ConstNodeRef material_of_every_block(const ryml::ConstNodeRef &material, ryml::Tree &completed) const;

        /// The mesh file read by rank 0 on its own (null on the other ranks): what a distributed run's
        /// output is written on, as a serial run writes it (FieldExport::gather_to).
        int read_serial_mesh(const CaseFile &config, std::shared_ptr<Mesh> &serial) const;
    };

}  // namespace sfem

#endif  // SFEM_ENABLE_RYAML
#endif  // SFEM_CASE_MESH_HPP
