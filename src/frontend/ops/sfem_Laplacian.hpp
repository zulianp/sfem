/**
 * @file sfem_Laplacian.hpp
 * @brief Laplacian operator for finite element analysis
 * 
 * This file defines the Laplacian operator, which implements the discrete
 * form of the Laplace operator -∇² for scalar fields. This operator is
 * commonly used in heat conduction, electrostatics, and other diffusion problems.
 */

#pragma once

#include "sfem_Op.hpp"

namespace sfem {

    /**
     * @brief Laplacian operator for scalar fields
     * 
     * The Laplacian operator implements the discrete form of the Laplace operator:
     * 
     * -∇²u = f
     * 
     * where:
     * - u is the scalar field (temperature, potential, etc.)
     * - f is the source term
     * 
     * This operator is used in various applications:
     * - Heat conduction problems
     * - Electrostatic problems
     * - Diffusion equations
     * - Poisson equations
     * 
     * The operator supports:
     * - Various element types (smesh::HEX8, smesh::TET4, etc.)
     * - Multiple matrix formats (CRS, diagonal)
     * - Low-order-refinement (LOR) and derefinement
     * - Performance tracking
     */
    class Laplacian final : public Op {
    public:
        const char *name() const override { return "Laplacian"; }
        //! the Dirichlet energy
        bool energy_or_potential_based() const override { return true; }
        inline bool is_linear() const override { return true; }
        inline ptrdiff_t  n_dofs_domain() const override;
        inline ptrdiff_t  n_dofs_image() const override;

        /**
         * @brief Create a Laplacian operator
         * @param space Function space (must have block_size == 1)
         * @return Unique pointer to the operator
         * 
         * The operator requires a scalar function space (block_size == 1).
         */
        static std::unique_ptr<Op> create(const std::shared_ptr<FunctionSpace> &space);

        /**
         * @brief Create a level-of-refinement (LOR) version
         * @param space Function space for LOR operator
         * @return Shared pointer to LOR operator
         */
        std::shared_ptr<Op> lor(const std::shared_ptr<FunctionSpace> &space) override;

        /**
         * @brief Create a derefined version
         * @param space Function space for derefined operator
         * @return Shared pointer to derefined operator
         */
        std::shared_ptr<Op> derefine(const std::shared_ptr<FunctionSpace> &space) override;

        /**
         * @brief Initialize the operator
         * @param block_names Optional list of block names to initialize
         * @return SFEM_SUCCESS on success, SFEM_FAILURE on error
         * 
         * Currently a no-op, but may be extended for future optimizations.
         */
        int initialize(const std::vector<std::string> &block_names = {}) override;

        /**
         * @brief Constructor
         * @param space Function space
         */
        Laplacian(const std::shared_ptr<FunctionSpace> &space);

        /**
         * @brief Destructor
         */
        ~Laplacian();

        // Matrix assembly methods
        int hessian_crs(const real_t *const  x,
                        const count_t *const rowptr,
                        const idx_t *const   colidx,
                        real_t *const        values) override;

        int hessian_crs_sym(const real_t *const  x,
                            const count_t *const rowptr,
                            const idx_t *const   colidx,
                            real_t *const        diag_values,
                            real_t *const        off_diag_values) override;

        int hessian_diag(const real_t *const /*x*/, real_t *const values) override;

        // Vector operations
        int gradient(const real_t *const x, real_t *const out) override;
        int apply(const real_t *const x, const real_t *const h, real_t *const out) override;
        int value(const real_t *x, real_t *const out) override;

        int gradient(const real_t *const x, real_t *const out, const ElementScope scope) override;
        int apply(const real_t *const x, const real_t *const h, real_t *const out, const ElementScope scope) override;
        int value(const real_t *x, real_t *const out, const ElementScope scope) override;

        bool team_supported() const override;
        int  team_prepare() override;
        int  team_apply(const Team         &team,
                        const real_t *const x,
                        const real_t *const h,
                        real_t *const       out,
                        const ElementScope  scope) override;

        int report(const real_t *const) override;

        /**
         * Per-block diffusion coefficient. Use var_name `"k"` (default 1). Copied through
         * `derefine` so SS GMG levels keep heterogeneous coefficients. The metric kept of the elements
         * is made again with it.
         */
        void set_value_in_block(const std::string &block_name, const std::string &var_name, const real_t value) override;
        void override_element_types(const std::vector<smesh::ElemType> &element_types) override;
        void set_option(const std::string &name, bool val) override;

#ifdef SFEM_ENABLE_RYAML
        std::shared_ptr<Op> create_from_yaml(const std::shared_ptr<FunctionSpace> &space,
                                             const ryml::ConstNodeRef             &node) override;
#endif

    private:
        class Impl;
        std::unique_ptr<Impl> impl_;
    };

    /// The six entries of the metric of a block's elements, by rows; one per macro element of a
    /// semi-structured mesh, taken as affine.
    SharedBuffer<jacobian_t *> laplacian_metric(const std::shared_ptr<smesh::Mesh> &mesh, smesh::block_idx_t block);

#ifdef SFEM_ENABLE_RYAML
    /// Initialises a Laplacian, of the host or the device, on the blocks `node` lists (on all without a list)
    /// with its coefficient, `kappa` or `k`; that of a block goes before the one of the node.
    int laplacian_from_yaml(Op &op, const ryml::ConstNodeRef &node);
#endif

} // namespace sfem 