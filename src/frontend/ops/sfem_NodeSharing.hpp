#pragma once

#include <memory>
#include <vector>

#include "sfem_ElementScope.hpp"
#include "sfem_aliases.hpp"
#include "smesh_buffer.hpp"
#include "smesh_mesh.hpp"

namespace sfem {

    /// Which nodes of a block the threads share when they split its elements as the generated kernels do
    /// (codegen::ElementShare): only these are added to atomically. A byte per node for every range of
    /// elements that is walked, marked at its first use, and again when the elements were reordered.
    class NodeSharing {
    public:
        struct View {
            int            threads{0};  ///< The threads the nodes are marked for, 0 if they are not
            const uint8_t *shared{nullptr};
        };

        explicit NodeSharing(std::shared_ptr<smesh::Mesh::Block> block) : block_(std::move(block)) {}

        /// For a region of as many threads as the calling one's, or as the next one would have. Marking
        /// takes threads: inside of a region nodes that are not marked yet stay so, and all are taken for
        /// shared (`Op::team_prepare` marks them before).
        View of(const ElementRange &range, const ptrdiff_t nnodes);

    private:
        struct Marks {
            ElementRange           range;
            ptrdiff_t              nnodes;
            int                    threads;
            size_t                 sample;
            SharedBuffer<uint8_t>  shared;
        };

        size_t sample(const ElementRange &range) const;

        std::shared_ptr<smesh::Mesh::Block> block_;
        std::vector<Marks>                  marks_;
    };

}  // namespace sfem
