#include "sfem_FunctionSpace.hpp"

#include <stddef.h>
#include <algorithm>
#include <cstddef>
#include <memory>

#include "sfem_MemoryLedger.hpp"
#include "sfem_aliases.hpp"
#include "sfem_corner_transfer.hpp"
#include "smesh_exchange.hpp"
#include "smesh_mesh.hpp"
#include "smesh_multiblock_graph.hpp"
#include "smesh_packed_mesh.hpp"

#ifdef SFEM_ENABLE_CUDA
#include "sfem_node_graph_cuda.hpp"
#endif

namespace sfem {

    class FunctionSpace::Impl {
    public:
        std::shared_ptr<Mesh> mesh;
        int                   block_size{1};
        // Multi-block support: dedicated element type for each block
        std::vector<smesh::ElemType> element_types;

        ptrdiff_t nlocal{0};
        ptrdiff_t nowned{0};
        ptrdiff_t nglobal{0};

        // CRS graph
        std::shared_ptr<CRSGraph>              node_to_node_graph;
        std::shared_ptr<CRSGraph>              dof_to_dof_graph;
        std::shared_ptr<CRSGraph>              element_node_graph;
        std::weak_ptr<CRSGraph>                device_element_node_graph;
        std::shared_ptr<CornerTransfer>            corner_transfer;
        SemiStructuredBasis                    basis{SemiStructuredBasis::MICRO};
        std::shared_ptr<FunctionSpace::PackedMesh> packed_mesh;
        //: old node id -> new node id, for the renumbering `packed_mesh` applied
        //: to `mesh` in place.  Kept because nothing else records it: anything
        //: still speaking the numbering the mesh had -- a nodeset read from a
        //: file, most of all -- is unreconstructable without it.
        //: synchronize's exchanges, host and device, built on first use: packing renumbers the
        //: nodes they name.
        std::shared_ptr<smesh::Exchange> exchange[2];

        ~Impl() {}

        // Helper method to get element type for a specific block
        smesh::ElemType get_element_type_for_block(int block) const {
            if (block < 0 || block >= static_cast<int>(element_types.size()) || element_types.empty()) {
                // Fallback to default element type
                return smesh::INVALID;
            }
            return element_types[block];
        }

        // Helper method to initialize element types from mesh blocks
        void initialize_element_types() {
            if (!mesh) return;

            size_t n_blocks = mesh->n_blocks();
            if (n_blocks > 0) {
                element_types.clear();
                element_types.reserve(n_blocks);

                for (size_t i = 0; i < n_blocks; ++i) {
                    auto block = mesh->block(i);
                    if (block) {
                        element_types.push_back(block->element_type());
                    } else {
                        // Fallback to default element type
                        element_types.push_back(smesh::INVALID);
                    }
                }
            }
        }

        void override_element_types(const smesh::ElemType element_type) {
            size_t n_blocks = mesh->n_blocks();
            if (n_blocks > 0) {
                element_types.clear();
                element_types.reserve(n_blocks);

                for (size_t i = 0; i < n_blocks; ++i) {
                    element_types.push_back(element_type);
                }
            }
        }

        void initialize_dof_counts() {
            if (!mesh) {
                nlocal  = 0;
                nowned  = 0;
                nglobal = 0;
                return;
            }

            const ptrdiff_t bs = block_size;
            if (mesh->is_distributed()) {
                auto dist = mesh->distributed();
                nlocal    = dist->n_nodes_local() * bs;
                nowned    = dist->n_nodes_owned() * bs;
                nglobal   = dist->n_nodes_global() * bs;
            } else {
                nlocal = nowned = nglobal = mesh->n_nodes() * bs;
            }
        }

        static bool mesh_all_semistructured(const Mesh &m) {
            if (m.n_blocks() == 0) {
                return false;
            }
            for (size_t b = 0; b < m.n_blocks(); ++b) {
                if (!smesh::is_semistructured_type(m.element_type(static_cast<smesh::block_idx_t>(b)))) {
                    return false;
                }
            }
            return true;
        }

        static bool mesh_all_proteus_hex8(const Mesh &m) {
            if (m.n_blocks() == 0) {
                return false;
            }
            for (size_t b = 0; b < m.n_blocks(); ++b) {
                if (m.element_type(static_cast<smesh::block_idx_t>(b)) != smesh::PROTEUS_HEX8) {
                    return false;
                }
            }
            return true;
        }

        /// Couples the nodes of every element, the elements given by groups of one type. Null on a failure.
        static std::shared_ptr<CRSGraph> create_graph(const std::vector<smesh::ElemType>      &types,
                                                      const std::vector<ptrdiff_t>            &n_elements,
                                                      const std::vector<const idx_t *const *> &elements,
                                                      const ptrdiff_t                          n_nodes) {
            count_t *rowptr{nullptr};
            idx_t   *colidx{nullptr};
            if (smesh::create_multiblock_crs_graph<idx_t, count_t>(static_cast<smesh::block_idx_t>(types.size()),
                                                                   types.data(),
                                                                   n_elements.data(),
                                                                   elements.data(),
                                                                   n_nodes,
                                                                   &rowptr,
                                                                   &colidx) != SFEM_SUCCESS) {
                return nullptr;
            }
            return std::make_shared<CRSGraph>(smesh::Buffer<count_t>::own(n_nodes + 1, rowptr, free, smesh::MEMORY_SPACE_HOST),
                                              smesh::Buffer<idx_t>::own(rowptr[n_nodes], colidx, free, smesh::MEMORY_SPACE_HOST));
        }

        int initialize_node_to_node_graph() {
            if (node_to_node_graph) return SFEM_SUCCESS;
            if (mesh && mesh_all_semistructured(*mesh)) {
                node_to_node_graph = mesh->node_to_node_graph();
                return node_to_node_graph ? SFEM_SUCCESS : SFEM_FAILURE;
            }

            // This is for nodal discretizations (CG)
            bool types_match_mesh = true;
            for (size_t b = 0; b < element_types.size(); ++b) {
                if (element_types[b] != mesh->element_type(static_cast<smesh::block_idx_t>(b))) {
                    types_match_mesh = false;
                    break;
                }
            }
            if (types_match_mesh) {
                node_to_node_graph = mesh->node_to_node_graph();
            } else {
                node_to_node_graph =
                        mesh->create_node_to_node_graph(static_cast<smesh::ElemType>(get_element_type_for_block(0)));
            }
            return SFEM_SUCCESS;
        }

        /// The scalar graph of the dofs: the node graph expanded per component, built only when
        /// asked for (a block operator reads the node graph, at a ninth of the column indices).
        int initialize_dof_to_dof_graph(const int block_size) {
            initialize_node_to_node_graph();
            if (block_size == 1) {
                dof_to_dof_graph = node_to_node_graph;
            } else if (!dof_to_dof_graph) {
                dof_to_dof_graph = node_to_node_graph->block_to_scalar(block_size);
            }
            return SFEM_SUCCESS;
        }
    };

    std::shared_ptr<CRSGraph> FunctionSpace::dof_to_dof_graph() {
        impl_->initialize_dof_to_dof_graph(this->block_size());
        return impl_->dof_to_dof_graph;
    }

    std::shared_ptr<CRSGraph> FunctionSpace::node_to_node_graph() {
        impl_->initialize_node_to_node_graph();

        return impl_->node_to_node_graph;
    }

    void FunctionSpace::set_semi_structured_basis(const SemiStructuredBasis basis) {
        impl_->basis              = basis;
        impl_->element_node_graph = nullptr;
        impl_->device_element_node_graph.reset();
        impl_->corner_transfer = nullptr;
    }

    FunctionSpace::SemiStructuredBasis FunctionSpace::semi_structured_basis() const { return impl_->basis; }

    bool FunctionSpace::micro_elements() const {
        return impl_->basis == SemiStructuredBasis::MICRO && has_semi_structured_mesh();
    }

    std::shared_ptr<CRSGraph> FunctionSpace::element_node_graph() {
        auto &mesh = *impl_->mesh;
        if (!Impl::mesh_all_semistructured(mesh) || impl_->basis == SemiStructuredBasis::MICRO) return node_to_node_graph();
        if (impl_->element_node_graph) return impl_->element_node_graph;

        const auto                        n_blocks = static_cast<smesh::block_idx_t>(mesh.n_blocks());
        std::vector<smesh::ElemType>      types(n_blocks);
        std::vector<ptrdiff_t>            n_elements(n_blocks);
        std::vector<const idx_t *const *> elements(n_blocks);
        for (smesh::block_idx_t b = 0; b < n_blocks; ++b) {
            types[b]      = mesh.element_type(b);
            n_elements[b] = mesh.n_elements(b);
            elements[b]   = mesh.elements(b)->data();
        }
        impl_->element_node_graph = Impl::create_graph(types, n_elements, elements, mesh.n_nodes());
        return impl_->element_node_graph;
    }

    std::shared_ptr<CRSGraph> FunctionSpace::element_node_graph(const ExecutionSpace es) {
#ifdef SFEM_ENABLE_CUDA
        if (es == EXECUTION_SPACE_DEVICE) {
            if (auto graph = impl_->device_element_node_graph.lock()) return graph;
            std::shared_ptr<CRSGraph> graph;
            auto                     &mesh  = *impl_->mesh;
            const bool                macro = Impl::mesh_all_semistructured(mesh) && impl_->basis != SemiStructuredBasis::MICRO;
            if (!(macro ? impl_->element_node_graph : impl_->node_to_node_graph)) {
                // Not where the graph couples the nodes of micro elements, or of elements that are not the mesh's.
                bool                      whole = true;
                std::vector<ElementGroup> groups;
                for (size_t b = 0; b < mesh.n_blocks(); ++b) {
                    const auto type = mesh.element_type(static_cast<smesh::block_idx_t>(b));
                    whole           = whole && (macro || (!smesh::is_semistructured_type(type) && impl_->element_types[b] == type));
                    if (whole) {
                        groups.push_back({smesh::elem_num_nodes(type),
                                          mesh.n_elements(static_cast<smesh::block_idx_t>(b)),
                                          mesh.block(b)->device_elements_SoA()->data()});
                    }
                }
                if (whole) graph = d_node_graph(mesh.n_nodes(), groups, default_device_stream());
            }
            if (!graph) graph = smesh::to_device(element_node_graph());
            impl_->device_element_node_graph = graph;
            return graph;
        }
#endif
        return element_node_graph();
    }

    std::shared_ptr<CornerTransfer> FunctionSpace::corner_transfer() {
        if (!impl_->corner_transfer) impl_->corner_transfer = create_corner_transfer(*this);
        return impl_->corner_transfer;
    }

    void FunctionSpace::account(MemoryLedger &ledger, const ExecutionSpace es) const {
        auto &mesh = *impl_->mesh;
        ledger.add(MemoryLedger::MESH, mesh.points());
        for (auto &block : mesh.blocks()) ledger.add(MemoryLedger::MESH, block->elements());
        if (es == EXECUTION_SPACE_DEVICE) {
            // Built by the device operators at their set-up.
            ledger.add(MemoryLedger::MESH, mesh.device_points_SoA());
            for (auto &block : mesh.blocks()) ledger.add(MemoryLedger::MESH, block->device_elements_SoA());
        }
        for (auto &graph : {impl_->node_to_node_graph, impl_->dof_to_dof_graph, impl_->element_node_graph}) {
            if (!graph) continue;
            ledger.add(MemoryLedger::GRAPH, graph->rowptr());
            ledger.add(MemoryLedger::GRAPH, graph->colidx());
        }
        if (const auto &t = impl_->corner_transfer) {
            for (auto &a : {t->corners_begin, t->nodes_begin, t->row_ptr, t->tets_begin}) ledger.add(MemoryLedger::GRAPH, a);
            for (auto &a : {t->corners, t->nodes, t->col_idx, t->tets, t->tets_at}) ledger.add(MemoryLedger::GRAPH, a);
        }
    }

    smesh::ElemType FunctionSpace::element_type(const int block) const { return impl_->get_element_type_for_block(block); }

    std::shared_ptr<FunctionSpace> FunctionSpace::derefine(const int to_level) {
        if (!has_semi_structured_mesh()) {
            SMESH_ERROR("Cannot derefine mesh!\n");
            return nullptr;
        }

        auto derefined_mesh = smesh::derefine(impl_->mesh, to_level);
        if (!derefined_mesh) {
            SMESH_ERROR("FunctionSpace::derefine: smesh::derefine failed\n");
            return nullptr;
        }

        // Homogeneous HEX SS at level 1 becomes HEX8. Mixed HEX+TET stays SS (B5.6).
        if (Impl::mesh_all_proteus_hex8(*derefined_mesh)) {
            derefined_mesh = smesh::sshex_to_hex8(derefined_mesh);
            if (!derefined_mesh) {
                SMESH_ERROR("FunctionSpace::derefine: sshex_to_hex8 failed\n");
                return nullptr;
            }
        }

        auto ret = std::make_shared<FunctionSpace>(derefined_mesh, impl_->block_size);
        ret->set_semi_structured_basis(impl_->basis);
        return ret;
    }

    FunctionSpace::FunctionSpace() : impl_(std::make_unique<Impl>()) {}

    std::shared_ptr<FunctionSpace> FunctionSpace::create(const std::shared_ptr<FunctionSpace::PackedMesh> &mesh, const int block_size) {
        auto ret               = std::make_shared<FunctionSpace>();
        ret->impl_->mesh       = mesh->mesh();
        ret->impl_->block_size = block_size;
        ret->impl_->packed_mesh = mesh;
        ret->impl_->initialize_element_types();
        ret->impl_->initialize_dof_counts();
        return ret;
    }

    FunctionSpace::FunctionSpace(const std::shared_ptr<Mesh> &mesh, const int block_size, const smesh::ElemType element_type)
        : impl_(std::make_unique<Impl>()) {
        impl_->mesh       = mesh;
        impl_->block_size = block_size;
        assert(block_size > 0);

        if (element_type == smesh::INVALID) {
            impl_->initialize_element_types();
        } else {
            impl_->override_element_types(element_type);
        }

        impl_->initialize_dof_counts();
    }
    FunctionSpace::~FunctionSpace() = default;

    bool FunctionSpace::has_semi_structured_mesh() const {
        return impl_->mesh && Impl::mesh_all_semistructured(*impl_->mesh);
    }

    const std::shared_ptr<Mesh> &FunctionSpace::mesh() const { return impl_->mesh; }

    int FunctionSpace::block_size() const { return impl_->block_size; }

    ptrdiff_t FunctionSpace::n_dofs() const { return impl_->nlocal; }

    ptrdiff_t FunctionSpace::n_dofs_owned() const { return impl_->nowned; }

    ptrdiff_t FunctionSpace::n_dofs_global() const { return impl_->nglobal; }

    SharedBuffer<geom_t *> FunctionSpace::points() { return impl_->mesh->points(); }

    std::shared_ptr<FunctionSpace> FunctionSpace::lor() const {
        auto ret = std::make_shared<FunctionSpace>(impl_->mesh, impl_->block_size);
        for (size_t i = 0; i < ret->impl_->element_types.size(); ++i) {
            const auto t = ret->impl_->element_types[i];
            if (t == smesh::TET10 || t == smesh::TRI6) {
                ret->impl_->element_types[i] = macro_type_variant(t);
            }
        }
        return ret;
    }

    int FunctionSpace::create_vector(ptrdiff_t *nlocal, ptrdiff_t *nglobal, real_t **values) {
        *nlocal  = impl_->nlocal;
        *nglobal = impl_->nglobal;
        *values  = (real_t *)malloc(sizeof(real_t) * impl_->nlocal);
        return SFEM_SUCCESS;
    }

    int FunctionSpace::destroy_vector(real_t *values) {
        free(values);
        return SFEM_SUCCESS;
    }

    // Helper method to get number of blocks (for internal use)
    size_t FunctionSpace::n_blocks() const {
        assert(mesh()->n_blocks() == impl_->element_types.size());
        return impl_->element_types.size();
    }

    // Helper method to check if this is a multi-block function space
    bool FunctionSpace::is_multi_block() const { return impl_->mesh && impl_->mesh->n_blocks() > 1; }

    std::vector<smesh::ElemType> FunctionSpace::element_types() const { return impl_->element_types; }

    static SharedBuffer<idx_t> identity_ids(const ptrdiff_t n) {
        auto ret = create_host_buffer<idx_t>(n);
        for (ptrdiff_t i = 0; i < n; ++i) ret->data()[i] = static_cast<idx_t>(i);
        return ret;
    }

    void FunctionSpace::number_nodes_as_in_file(Mesh &mesh) {
        if (!mesh.node_mapping()) mesh.set_node_mapping(identity_ids(mesh.n_nodes()));
    }

    int FunctionSpace::initialize_packed_mesh() {
        // The renumbering moves the mesh's node_mapping with the nodes. A mesh read whole has none;
        // give it the identity, so that a written mesh still says which node of its file each of
        // its nodes is (a block-selective read already set one).
        if (impl_->mesh->comm()->size() == 1) number_nodes_as_in_file(*impl_->mesh);

        impl_->packed_mesh = FunctionSpace::PackedMesh::create(impl_->mesh, {}, true);
        if (!impl_->packed_mesh) return SFEM_FAILURE;
        // Everything keyed by node number describes the numbering before.
        for (auto &e : impl_->exchange) e.reset();
        impl_->node_to_node_graph.reset();
        impl_->dof_to_dof_graph.reset();
        impl_->element_node_graph.reset();
        impl_->device_element_node_graph.reset();
        impl_->corner_transfer.reset();
        return SFEM_SUCCESS;
    }

    bool FunctionSpace::has_packed_mesh() const { return static_cast<bool>(impl_->packed_mesh); }

    smesh::Exchange *FunctionSpace::exchange_for(const ExecutionSpace es, int *const status) {
        auto &impl = *impl_;
        *status    = SFEM_SUCCESS;
        if (!impl.mesh->is_distributed() || impl.mesh->comm()->size() == 1) return nullptr;
        auto &exchange = impl.exchange[es == EXECUTION_SPACE_DEVICE ? 1 : 0];
        if (!exchange) {
            exchange = smesh::Exchange::create_nodal(impl.mesh, smesh::Exchange::ExchangeScope::GhostsAndAura, es);
            if (!exchange) *status = SFEM_FAILURE;
        }
        return exchange.get();
    }

    int FunctionSpace::synchronize(real_t *const x, const ExecutionContext &context) {
        if (synchronize_begin(x, context) != SFEM_SUCCESS) return SFEM_FAILURE;
        return synchronize_end(context);
    }

    int FunctionSpace::add_to_owners(real_t *const x, const ExecutionSpace es) {
        int  status   = SFEM_SUCCESS;
        auto exchange = exchange_for(es, &status);
        if (!exchange) return status;
        return exchange->scatter_add(x, impl_->block_size) == SMESH_SUCCESS ? SFEM_SUCCESS : SFEM_FAILURE;
    }

    int FunctionSpace::synchronize_begin(real_t *const x, const ExecutionContext &context) {
        int  status   = SFEM_SUCCESS;
        auto exchange = exchange_for(context.space(), &status);
        return exchange ? exchange->gather_begin(x, impl_->block_size, context.stream()) : status;
    }

    int FunctionSpace::synchronize_end(const ExecutionContext &context) {
        int  status   = SFEM_SUCCESS;
        auto exchange = exchange_for(context.space(), &status);
        return exchange ? exchange->gather_wait() : status;
    }

    const std::shared_ptr<FunctionSpace::PackedMesh> &FunctionSpace::packed_mesh() { return impl_->packed_mesh; }

    SharedBuffer<idx_t> FunctionSpace::file_node_ids() const {
        const auto     &mesh    = impl_->mesh;
        const ptrdiff_t n_nodes = mesh->n_nodes();

        if (mesh->is_distributed() && mesh->comm()->size() > 1) {
            auto ids = mesh->distributed()->node_mapping();
            if (!ids || (ptrdiff_t)ids->size() < n_nodes) return nullptr;
            auto ret = create_host_buffer<idx_t>(n_nodes);
            std::copy(ids->data(), ids->data() + n_nodes, ret->data());
            return ret;
        }

        if (auto ids = mesh->node_mapping()) return (ptrdiff_t)ids->size() == n_nodes ? ids : nullptr;

        return identity_ids(n_nodes);
    }

    SharedBuffer<idx_t> FunctionSpace::nodes_from_file_ids(const SharedBuffer<idx_t> &ids,
                                                           SharedBuffer<ptrdiff_t>   *positions) const {
        SFEM_TRACE_SCOPE("FunctionSpace::nodes_from_file_ids");

        const auto file_ids = file_node_ids();
        if (!file_ids) {
            SFEM_ERROR("A list of nodes needs the number of every node in the mesh file, which this mesh does not have\n");
            return nullptr;
        }

        const auto        &comm    = impl_->mesh->comm();
        const ptrdiff_t    n_nodes = impl_->mesh->n_nodes();
        const ptrdiff_t    n_owned = impl_->nowned / impl_->block_size;
        const idx_t *const in_file = file_ids->data();
        const idx_t *const list    = ids->data();
        const ptrdiff_t    size    = ids->size();

        ptrdiff_t n_file = 0;
        for (ptrdiff_t i = 0; i < n_nodes; ++i) n_file = std::max(n_file, ptrdiff_t(in_file[i]) + 1);
        n_file = comm->max(n_file);

        auto         local   = create_host_buffer<idx_t>(n_file);
        idx_t *const to_node = local->data();
        for (ptrdiff_t i = 0; i < n_file; ++i) to_node[i] = -1;
        for (ptrdiff_t i = 0; i < n_nodes; ++i) to_node[in_file[i]] = static_cast<idx_t>(i);

        ptrdiff_t n_here = 0, n_owned_here = 0;
        for (ptrdiff_t i = 0; i < size; ++i) {
            const idx_t node = list[i] >= 0 && list[i] < n_file ? to_node[list[i]] : idx_t(-1);
            n_here += node >= 0;
            n_owned_here += node >= 0 && node < n_owned;
        }

        const ptrdiff_t n_missing = size - comm->sum(n_owned_here);
        if (n_missing != 0) {
            if (comm->sum(n_owned) == n_file) {
                SFEM_ERROR("%ld of the %ld nodes of a list are no nodes of the mesh, which has %ld\n",
                           (long)n_missing,
                           (long)size,
                           (long)n_file);
                return nullptr;
            }
            if (comm->rank() == 0) {
                printf("%ld of the %ld nodes of a list are not in the blocks that were read\n", (long)n_missing, (long)size);
            }
        }

        auto ret = create_host_buffer<idx_t>(n_here);
        auto pos = create_host_buffer<ptrdiff_t>(n_here);
        for (ptrdiff_t i = 0, k = 0; i < size; ++i) {
            const idx_t node = list[i] >= 0 && list[i] < n_file ? to_node[list[i]] : idx_t(-1);
            if (node < 0) continue;
            ret->data()[k]   = node;
            pos->data()[k++] = i;
        }
        if (positions) *positions = pos;
        return ret;
    }
}  // namespace sfem

