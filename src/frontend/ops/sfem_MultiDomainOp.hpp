/**
 * @file sfem_MultiDomainOp.hpp
 * @brief Multi-domain operator support for finite element analysis
 * 
 * This file defines the OpDomain and MultiDomainOp classes that provide
 * support for operators that work across multiple mesh domains/blocks.
 */

#pragma once

#include "sfem_Op.hpp"
#include "sfem_Parameters.hpp"
#include "smesh_mesh.hpp"

#include <map>
#include <string>
#include <functional>

namespace sfem {

    /// A semi-structured domain handed over whole, to kernels that walk its macro elements.
    struct MacroElements {
        int  level{0};
        bool affine{false};  ///< Whether the domain's `user_data` holds the geometry of the first micro element,
                             ///< and that gives the others' (codegen::MacroHexahedron, codegen::MacroTetrahedron).
    };

    class NodeSharing;

    /**
     * @brief Represents a single domain within a multi-domain operator
     * 
     * Each domain contains:
     * - Element type for the domain
     * - Reference to the mesh block
     * - Parameters specific to this domain
     */
    struct OpDomain {
    public:
        using SharedBlock = std::shared_ptr<smesh::Mesh::Block>;
        smesh::ElemType    element_type;  ///< Element type for this domain
        SharedBlock      block;         ///< Reference to the mesh block
        SharedParameters parameters;     ///< Domain-specific parameters
        std::shared_ptr<void> user_data; ///< User data for the domain
        int micro_element{-1};           ///< Which micro-element view of its block this is, -1 for the whole block
        std::shared_ptr<const MacroElements> macro{};  ///< Of a semi-structured domain handed over whole, else null
        std::shared_ptr<NodeSharing> sharing{};  ///< Of the whole block, a micro element's views' too: the nodes threads share
    };

    /// The micro elements of an element: L^3 of a semi-structured hexahedron or tetrahedron of level L,
    /// else 1.
    int micro_elements_per_element(const smesh::ElemType type);

    /// Their type: HEX8 or TET4; `type` itself where there are none.
    smesh::ElemType micro_element_type(const smesh::ElemType type);

    /// The node rows of one micro element of every element of a semi-structured block, in HEX8 or TET4
    /// order: they view `elements`, on the host or the device. Of a hexahedron, micro element (x, y, z)
    /// is x + L (y + L z); of a tetrahedron, they go as smesh::sstet4_to_standard_tet4_mesh writes them.
    SharedBuffer<idx_t *> micro_element_rows(const smesh::ElemType        type,
                                             const int                    micro_element,
                                             const SharedBuffer<idx_t *> &elements);

    /// Whether the nodes of every macro element of the mesh, hexahedra and tetrahedra, are where the affine map
    /// of its corners puts them, on all the ranks: what the kernels of macro elements with one metric need. A HEX8 is one
    /// of level 1.
    bool affine_macro_elements(const smesh::Mesh &mesh);

    /// Gives an operator the kernels of affine elements (`ASSUME_AFFINE`) where the elements of `space` are
    /// (`affine_macro_elements`): the same operator, its product two to four times faster on HEX8. It keeps their
    /// Jacobians, so not one whose mesh moves later. After its `initialize`.
    /// @return Whether it has them.
    bool assume_affine_where_exact(Op &op, const FunctionSpace &space);

    /**
     * @brief Manages multiple domains for operators that work across multiple mesh blocks
     * 
     * This class provides a unified interface for operators that need to work
     * with multiple mesh domains/blocks. It handles:
     * - Domain initialization from block names
     * - Iteration over domains
     * - Element type overrides
     * - LOR and derefinement operations
     */
    class MultiDomainOp {
    public:
        /**
         * @brief Constructor
         * @param space Function space
         * @param block_names Optional list of specific block names to include
         * 
         * If block_names is empty, includes all blocks from the mesh.
         * Otherwise, only includes the specified blocks.
         */
        MultiDomainOp(const std::shared_ptr<FunctionSpace> &space, const std::vector<std::string> &block_names);

        /**
         * @brief Iterate over all domains with a function
         * @param func Function to apply to each domain
         * @return SFEM_SUCCESS if all iterations succeed, first error code otherwise
         * 
         * The function should take a const OpDomain& parameter and return int.
         *
         * A semi-structured domain set_micro_elements splits comes as the views of its micro elements,
         * or, where `whole` is given and takes it, once as it is: `OpDomain::macro` is then set,
         * `block` is the semi-structured block, `element_type` its micro elements' type and
         * `user_data` the geometry of the first shape.
         */
        int iterate(const std::function<int(const OpDomain &)>  &func,
                    const std::function<bool(const OpDomain &)> &whole = nullptr);
        /// The views iterate() makes on first use (micro elements), made now: before the
        /// threads of a region iterate together (Op::team_prepare).
        void prepare_views();
        /// The nodes the threads share, marked for every scope a team product may have (NodeSharing).
        void prepare_sharing(const smesh::Mesh &mesh);

        /**
         * @brief Hand a semi-structured hex, tet or quad domain to `iterate` as its micro elements
         *
         * For an operator whose kernels are elements, not semi-structured macro elements (the
         * generated ones), on a space whose basis is micro-element (FunctionSpace::micro_elements).
         * A level-L domain is then L^3 HEX8 or TET4 or L^2 QUAD4 domains: one micro element of every macro
         * element at once, its node rows the macro connectivity's rows at the micro element's
         * corners -- views, nothing copied, on the device either (es) -- with the domain's parameters
         * and no user data but cache_geometry's: the kernels read their geometry from the micro
         * nodes.
         */
        void set_micro_elements(bool micro, ExecutionSpace es = EXECUTION_SPACE_HOST);
        bool micro_elements() const { return micro_; }
        /// Whether `iterate` hands `domain` over as micro-element views. They share the block's
        /// name: what is stored per block takes `OpDomain::micro_element` besides it.
        bool splits(const OpDomain &domain) const;
        /// How many views `iterate` makes of `domain`: 1 for a whole block.
        int n_micro_elements(const OpDomain &domain) const;
        /// The element type `iterate` hands `domain` over with.
        smesh::ElemType iterated_type(const OpDomain &domain) const;

        /// Sets a domain's user data from its elements, block `block_id` of `mesh`.
        using GeometryOf = std::function<int(OpDomain &domain, const std::shared_ptr<smesh::Mesh> &mesh, smesh::block_idx_t block_id)>;
        /**
         * @brief What the domains keep of their elements' geometry, for the element types that need it
         *
         * `fill` is called for every whole block, and for the views of one per Jacobian: micro
         * elements that are translates of each other have one where the macro elements are affine,
         * and share what it sets. The mesh it gets for a view holds that view alone.
         */
        int cache_geometry(const std::shared_ptr<smesh::Mesh>         &mesh,
                           const std::function<bool(smesh::ElemType)> &needed,
                           const GeometryOf                           &fill);
        /// Everything cache_geometry made, once each.
        void each_geometry(const std::function<void(const std::shared_ptr<void> &)> &func) const;

        /**
         * @brief Abort if any selected domain has no operator kernel
         *
         * WEDGE / PYRAMID (unstructured or SS) get an explicit hex-dominant message.
         * Do not concatenate mixed SoA as a substitute for a missing kernel.
         */
        int require_supported_types(const char *op_name, const std::function<bool(smesh::ElemType)> &has_kernel) const;

        /**
         * @brief Override element types for all domains
         * @param element_types Vector of element types (must match domain count)
         */
        void override_element_types(const std::vector<smesh::ElemType> &element_types);

        /**
         * @brief Create a low-order-refinement (LOR) version
         * @param space Function space for LOR operator
         * @param block_names Block names for the new operator
         * @return Shared pointer to LOR operator
         */
        std::shared_ptr<MultiDomainOp> lor(const std::shared_ptr<FunctionSpace> &space,
                                              const std::vector<std::string> &block_names);

        /**
         * @brief Create a derefined version
         * @param space Function space for derefined operator
         * @param block_names Block names for the new operator
         * @return Shared pointer to derefined operator
         */
        std::shared_ptr<MultiDomainOp> derefine(const std::shared_ptr<FunctionSpace> &space,
                                                   const std::vector<std::string> &block_names);

        /**
         * @brief Print information about all domains
         */
        void print_info();

        /**
         * @brief Get the domains map
         * @return Reference to the domains map
         */
        const std::map<std::string, OpDomain>& domains() const { return domains_; }
         std::map<std::string, OpDomain>& domains()  { return domains_; }

        /**
         * @brief Set a value in a block
         * @param block_name Name of the block, or empty for every block of the operator
         * @param var_name Name of the variable
         * @param value Value to set
         */
        void set_value_in_block(const std::string &block_name, const std::string &var_name, const real_t value);

        /// The names of the operator's blocks.
        std::vector<std::string> block_names() const;
        /// The parameters of the blocks with the same name in `from`.
        void copy_parameters(const MultiDomainOp &from);
        /// The same blocks and parameters on another level of the mesh, without user data.
        std::shared_ptr<MultiDomainOp> on_level(const std::shared_ptr<FunctionSpace> &space) const;

    private:
        std::map<std::string, OpDomain> domains_;  ///< Map of domain name to domain info
        bool                            micro_{false};
        ExecutionSpace                  es_{EXECUTION_SPACE_HOST};
        /// The micro-element views of each semi-structured domain, built on first use.
        std::map<std::string, std::vector<OpDomain>> micro_views_;
        std::vector<OpDomain>                       &micro_views(const std::string &name, const OpDomain &domain);
        /// The same domains as `iterate` hands them over whole, made with the views.
        std::map<std::string, OpDomain> macro_views_;
    };

} // namespace sfem 
