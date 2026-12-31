#include "sfem_ssmgc.hpp"
#include "smesh_semistructured.hpp"
#include "smesh_sshex8_graph.hpp"

#include "sfem_BSR.hpp"
#include "sfem_ContactConditions.hpp"
#include "sfem_Function.hpp"
#include "sfem_LinearOperatorFactory.hpp"
#include "sfem_Transfer.hpp"
#include "sfem_blas_factory.hpp"
#include "sfem_MixedPrecisionShiftableBlockSymJacobi.hpp"
#include "sfem_ShiftableJacobi.hpp"
#include "sfem_Stationary.hpp"
#include "sfem_cg.hpp"
#include "smesh_env.hpp"
#include "smesh_ssedge_restriction.hpp"
#include "smesh_ssquad4.hpp"
#include "smesh_ssquad4_prolongation.hpp"
#include "smesh_ssquad4_restriction.hpp"
#include "smesh_sstet4.hpp"
#include "smesh_sstri_restriction.hpp"

#include "sfem_lumped_galerkin.hpp"

#include "smesh_device_buffer.hpp"
#include "smesh_exchange.hpp"

#include <algorithm>
#include <cstring>
#include <unordered_map>
#include <vector>

#ifdef SFEM_ENABLE_CUDA
// #include "cu_ssquad4_interpolate.hpp"
#include "sfem_Function_incore_cuda.hpp"
#include "sfem_ShiftedPenaltyKernels_cuda.hpp"
#include "sfem_BLAS_cuda.hpp"
#include "sfem_ssmgc_kernels.hpp"
#endif

namespace sfem {
    static bool is_root_rank(const std::shared_ptr<Communicator> &comm) { return !comm || comm->rank() == 0; }

    // Packed 3x3 SPD block: [xx, xy, xz, yy, yz, zz]. hessian_diag is AOS (xx,yy,zz) per node.
    static void pack_nodal_diag_to_block_sym6(const ptrdiff_t         n_nodes,
                                              const real_t *const     d3,
                                              real_t *const           d6,
                                              const ExecutionContext &context) {
        SFEM_UNUSED(context);
        if (n_nodes <= 0 || !d3 || !d6) {
            return;
        }
#ifdef SFEM_ENABLE_CUDA
        if (context.space() == EXECUTION_SPACE_DEVICE) {
            pack_nodal_diag_to_block_sym6_device(n_nodes, d3, d6, context.stream());
            return;
        }
#endif
#pragma omp parallel for
        for (ptrdiff_t i = 0; i < n_nodes; ++i) {
            d6[i * 6 + 0] = d3[i * 3 + 0];
            d6[i * 6 + 1] = real_t(0);
            d6[i * 6 + 2] = real_t(0);
            d6[i * 6 + 3] = d3[i * 3 + 1];
            d6[i * 6 + 4] = real_t(0);
            d6[i * 6 + 5] = d3[i * 3 + 2];
        }
    }

    static void refill_block_jacobi_diag(const std::shared_ptr<Function> &f,
                                         const real_t *const              x,
                                         const SharedBuffer<real_t>      &block6,
                                         const SharedBuffer<real_t>      &scratch3,
                                         const ExecutionSpace             es) {
        if (!block6) {
            return;
        }
        if (f->is_linear()) {
            f->hessian_block_diag_sym(x, block6->data());
            return;
        }
        if (!scratch3 || !x) {
            return;
        }
        auto b = sfem::blas<real_t>(es);
        b->zeros(scratch3->size(), scratch3->data());
        f->hessian_diag(x, scratch3->data());
        pack_nodal_diag_to_block_sym6(static_cast<ptrdiff_t>(block6->size() / 6), scratch3->data(), block6->data(), es);
    }

    static bool hierarchical_state_is_prefix(const std::shared_ptr<FunctionSpace> &fine,
                                             const std::shared_ptr<FunctionSpace> &coarse) {
        if (!fine || !coarse) {
            return false;
        }
        if (mesh_is_mpi(fine->mesh())) {
            return false;
        }
        return coarse->n_dofs_owned() <= fine->n_dofs_owned();
    }

    static void inject_fine_state_host(const std::shared_ptr<FunctionSpace> &fine_space,
                                       const std::shared_ptr<FunctionSpace> &coarse_space,
                                       const real_t *const                   x_fine,
                                       real_t *const                         x_coarse) {
        const int       bs             = fine_space->block_size();
        const ptrdiff_t n_coarse_dofs  = coarse_space->n_dofs();
        const ptrdiff_t n_coarse_nodes = n_coarse_dofs / bs;

        auto fm = fine_space->mesh();
        auto cm = coarse_space->mesh();
        if (!mesh_is_mpi(fm) || !cm || !cm->distributed() || !fm->distributed() || !fm->distributed()->node_mapping() ||
            !cm->distributed()->node_mapping()) {
            auto b = sfem::blas<real_t>(EXECUTION_SPACE_HOST);
            b->zeros(n_coarse_dofs, x_coarse);
            b->copy(n_coarse_dofs, x_fine, x_coarse);
            return;
        }

        auto b = sfem::blas<real_t>(EXECUTION_SPACE_HOST);
        b->zeros(n_coarse_dofs, x_coarse);

        const ptrdiff_t n_fine_local   = fm->n_nodes();
        const ptrdiff_t n_coarse_local = cm->n_nodes();
        const ptrdiff_t n_coarse_owned = coarse_space->n_dofs_owned() / bs;
        auto            fmap           = fm->distributed()->node_mapping()->data();
        auto            cmap           = cm->distributed()->node_mapping()->data();

        std::unordered_map<smesh::large_idx_t, idx_t> gid_to_fine;
        gid_to_fine.reserve(static_cast<size_t>(n_fine_local));
        for (ptrdiff_t i = 0; i < n_fine_local; ++i) {
            gid_to_fine.emplace(fmap[i], static_cast<idx_t>(i));
        }

        for (ptrdiff_t j = 0; j < n_coarse_local && j < n_coarse_nodes; ++j) {
            auto it = gid_to_fine.find(cmap[j]);
            if (it == gid_to_fine.end()) {
                if (j < n_coarse_owned) {
                    SFEM_ERROR("NL SPMG: coarse owned node %ld has no fine local counterpart\n", (long)j);
                }
                continue;
            }
            const ptrdiff_t fi = it->second;
            for (int d = 0; d < bs; ++d) {
                x_coarse[j * bs + d] = x_fine[fi * bs + d];
            }
        }

        auto ex = smesh::Exchange::create_nodal(cm, smesh::Exchange::ExchangeScope::GhostsAndAura);
        if (ex) {
            ex->gather(x_coarse, bs);
        }
    }

    static void inject_fine_state(const std::shared_ptr<FunctionSpace> &fine_space,
                                  const std::shared_ptr<FunctionSpace> &coarse_space,
                                  const real_t *const                   x_fine,
                                  real_t *const                         x_coarse,
                                  const ExecutionSpace                  es) {
        if (!fine_space || !coarse_space || !x_fine || !x_coarse) {
            return;
        }

        if (hierarchical_state_is_prefix(fine_space, coarse_space)) {
            auto            b             = sfem::blas<real_t>(es);
            const ptrdiff_t n_coarse_dofs = coarse_space->n_dofs();
            b->copy(n_coarse_dofs, x_fine, x_coarse);
            return;
        }

#ifdef SFEM_ENABLE_CUDA
        if (es == EXECUTION_SPACE_DEVICE) {
            auto            fm    = fine_space->mesh();
            const int       bs    = fine_space->block_size();
            const ptrdiff_t n_f   = static_cast<ptrdiff_t>(fm->n_nodes()) * bs;
            const ptrdiff_t n_c   = coarse_space->n_dofs();
            auto            x_f_h = sfem::create_host_buffer<real_t>(n_f);
            auto            x_c_h = sfem::create_host_buffer<real_t>(n_c);
            device_to_host(static_cast<size_t>(n_f), x_fine, x_f_h->data());
            inject_fine_state_host(fine_space, coarse_space, x_f_h->data(), x_c_h->data());
            host_to_device(static_cast<size_t>(n_c), x_c_h->data(), x_coarse);
            return;
        }
#endif
        inject_fine_state_host(fine_space, coarse_space, x_fine, x_coarse);
    }
    std::shared_ptr<ShiftedPenalty<real_t>> create_shifted_penalty(const std::shared_ptr<Function>         &f,
                                                                   const std::shared_ptr<ContactConditions> contact_conds,

                                                                   const std::shared_ptr<Input> & /*in*/) {
        // Whatever operator format it is given: its norms and decisions are this rank's alone.
        if (f->space()->mesh()->comm()->size() > 1) {
            SFEM_ERROR("create_shifted_penalty: single-level ShiftedPenalty runs on one process only; on %d use "
                       "ShiftedPenaltyMultigrid (create_ssmgc, SFEM_USE_SPMG=1)\n",
                       f->space()->mesh()->comm()->size());
            return nullptr;
        }
        const enum ExecutionSpace es          = f->execution_space();
        auto                      fs          = f->space();
        const int                 block_size  = fs->block_size();
        auto                      cc_op       = contact_conds->linear_constraints_op();
        auto                      cc_op_t     = contact_conds->linear_constraints_op_transpose();
        auto                      upper_bound = sfem::create_buffer<real_t>(contact_conds->n_constrained_dofs(), es);
        contact_conds->signed_distance(upper_bound->data());

        int  sym_block_size = (block_size == 3 ? 6 : 3);
        auto normal_prod    = sfem::create_buffer<real_t>(sym_block_size * contact_conds->n_constrained_dofs(), es);
        contact_conds->hessian_block_diag_sym(nullptr, normal_prod->data());
        auto sbv = sfem::create_sparse_block_vector(contact_conds->node_mapping(es), normal_prod);

        auto sp = std::make_shared<sfem::ShiftedPenalty<real_t>>();

        auto linear_op = sfem::create_linear_operator(op_type::MATRIX_FREE, f, nullptr, es);
        sp->set_op(linear_op);
#ifdef SFEM_ENABLE_CUDA
        if (es == EXECUTION_SPACE_DEVICE) {
            sp->blas = GPUBLAS<real_t>::create();
            GPUShiftedPenaltyKernels<real_t>::build(sp->impl);
        } else
#endif
        {
            sp->default_init();
        }

        sp->set_atol(by_precision<real_t>(1e-12, 1e-6));
        sp->set_max_it(20);
        sp->set_max_inner_it(30);
        sp->set_damping(1);
        sp->set_penalty_param(10);

        auto cg     = sfem::create_cg(linear_op, es);
        cg->verbose = false;
        auto diag   = sfem::create_buffer<real_t>((fs->n_dofs() / block_size) * (block_size == 3 ? 6 : 3), es);
        auto mask   = sfem::create_buffer<mask_t>(mask_count(fs->n_dofs()), es);

        f->constraints_mask(mask->data());

        if (f->hessian_block_diag_sym(nullptr, diag->data()) == SFEM_SUCCESS) {
            auto sj = sfem::create_shiftable_block_sym_jacobi(fs->block_size(), diag, mask, es);
            cg->set_preconditioner_op(sj);
        }

        cg->set_atol(1e-12);
        cg->set_rtol(1e-4);
        cg->set_max_it(20000);

        sp->linear_solver_ = cg;
        // sp->enable_steepest_descent(SFEM_USE_STEEPEST_DESCENT);

        sp->verbose = true;

        sp->set_upper_bound(upper_bound);
        sp->set_constraints_op(cc_op, cc_op_t, sbv);
        return sp;
    }

    template <typename T>
    class SSMGC<T>::Impl {
    public:
        std::shared_ptr<ContactConditions> contact_conds;
        std::shared_ptr<Operator<T>>       linear_constraints_op;
        std::shared_ptr<Operator<T>>       linear_constraints_op_transpose;

        class Level_t {
        public:
            std::shared_ptr<SparseBlockVector<T>> sbv;
            std::shared_ptr<Buffer<uint16_t>>     count;
            std::shared_ptr<Buffer<idx_t *>>      sides;
            SurfaceNodes                          nodes;  // what `sides` numbers; the constraints are at the owned ones
            std::shared_ptr<Function>             function;

            void print(std::ostream &os = std::cout) {
                os << "-----------------------\n";
                os << "SBV\n";
                os << "- block_size: " << sbv->block_size() << "\n";
                os << "- n_blocks:   " << sbv->n_blocks() << "\n";

                if (count)
                    os << "count:    " << count->size() << "\n";
                else
                    os << "no count\n";

                os << "sides:        " << sides->extent(0) << " x " << sides->extent(1) << "\n";
                os << "mapping:      " << nodes.owned->size() << "\n";
                os << "ndofs:        " << function->space()->n_dofs() << "\n";
                os << "-----------------------\n";
            }
        };

        std::vector<std::shared_ptr<Level_t>>     levels;
        std::vector<std::shared_ptr<Operator<T>>> restrict_sbv;
        std::vector<std::shared_ptr<Operator<T>>> restrict_penalization;

        std::shared_ptr<Buffer<T>>                  upper_bound;
        std::shared_ptr<ShiftedPenaltyMultigrid<T>> mg;

        void check() {
            for (auto &l : levels) {
                if (l->count && l->nodes.owned->size() > l->count->size()) {
                    SFEM_ERROR("Mapping larger than incidence count! %ld > %ld\n",
                               (long)l->nodes.owned->size(),
                               (long)l->count->size());
                }
            }

            const int nlevels = levels.size();
            for (int l = 0; l < nlevels - 1; l++) {
                if (static_cast<ptrdiff_t>(levels[l]->nodes.owned->size()) != restrict_penalization[l]->cols()) {
                    SFEM_ERROR("Mapping and restrict_penalization inconsistent sizes! %ld != %ld\n",
                               (long)levels[l]->nodes.owned->size(),
                               (long)restrict_penalization[l]->cols());
                }
            }
        }

        // The coarse level's nodes among the fine level's, whose positions `sides` holds. On several ranks the
        // sides are renumbered, in a copy.
        static SurfaceNodes coarse_surface_nodes(const SurfaceNodes          &fine,
                                                 const std::shared_ptr<Mesh> &fine_mesh,
                                                 const std::shared_ptr<Mesh> &coarse_mesh,
                                                 SharedBuffer<idx_t *>       &sides) {
            const ptrdiff_t n_sides = sides->extent(1);
            if (!fine.exchange) {
                // The hierarchical numbering has the coarse nodes first
                const ptrdiff_t n =
                        n_sides ? smesh::nxe_max_node_id(n_sides, sides->extent(0), sides->data()) + ptrdiff_t(1) : ptrdiff_t(0);
                return SurfaceNodes::create(coarse_mesh, view(fine.owned, 0, n), sides);
            }

            const auto fine_id   = fine_mesh->distributed()->node_mapping()->data();
            const auto coarse_id = coarse_mesh->distributed()->node_mapping()->data();
            const auto copy      = create_host_buffer<idx_t>(sides->extent(0), n_sides);
            const auto numbers   = create_host_buffer<idx_t>(fine.all->size());
            std::fill_n(numbers->data(), numbers->size(), SFEM_IDX_INVALID);
            std::unordered_map<smesh::large_idx_t, idx_t> number_of;
            for (size_t r = 0; r < sides->extent(0); ++r) {
                for (ptrdiff_t e = 0; e < n_sides; ++e) {
                    const idx_t i      = sides->data()[r][e];
                    idx_t      &number = numbers->data()[i];
                    if (number == SFEM_IDX_INVALID) {
                        number = static_cast<idx_t>(number_of.size());
                        number_of.emplace(fine_id[fine.all->data()[i]], number);
                    }
                    copy->data()[r][e] = number;
                }
            }

            const auto nodes = create_host_buffer<idx_t>(number_of.size());
            size_t     found = 0;
            for (ptrdiff_t i = 0; i < coarse_mesh->n_nodes(); ++i) {
                const auto it = number_of.find(coarse_id[i]);
                if (it == number_of.end()) continue;
                nodes->data()[it->second] = static_cast<idx_t>(i);
                ++found;
            }
            if (found != number_of.size()) {
                SFEM_ERROR("create_ssmgc: %ld contact nodes are missing on the derefined mesh\n", (long)(number_of.size() - found));
            }
            sides = copy;
            return SurfaceNodes::create(coarse_mesh, nodes, sides);
        }

        // `op`, from this rank's faces, completed between the ranks (host: ContactConditions refuses the
        // device on several ranks).
        static std::shared_ptr<Operator<T>> restriction_between_ranks(const std::shared_ptr<Operator<T>> &op,
                                                                      const SurfaceNodes                 &fine,
                                                                      const SurfaceNodes                 &coarse,
                                                                      const int                           block_size,
                                                                      const ExecutionSpace                es) {
            if (!fine.exchange) {
                return op;
            }
            const auto x_all = create_host_buffer<T>(fine.all->size() * block_size);
            const auto y_all = create_host_buffer<T>(coarse.all->size() * block_size);
            return make_op<T>(
                    coarse.owned->size() * block_size,
                    fine.owned->size() * block_size,
                    [=](const T *const x, T *const y) {
                        std::copy_n(x, fine.owned->size() * block_size, x_all->data());
                        fine.exchange->gather(x_all->data(), block_size);
                        std::fill_n(y_all->data(), y_all->size(), T(0));
                        op->apply(x_all->data(), y_all->data());
                        coarse.exchange->scatter_add(y_all->data(), block_size);
                        std::copy_n(y_all->data(), coarse.owned->size() * block_size, y);
                    },
                    es);
        }

        static void zero_sbv_data(const std::shared_ptr<SparseBlockVector<T>> &sbv) {
            auto data = sbv->data();
#ifdef SFEM_ENABLE_CUDA
            if (data->mem_space() == MEMORY_SPACE_DEVICE) {
                d_memset(data->data(), 0, data->size() * sizeof(T));
                return;
            }
#endif
            std::memset(data->data(), 0, data->size() * sizeof(T));
        }

        void restrict_contact_constraints() {
            SFEM_TRACE_SCOPE("SPMG::restrict_contact_constraints");
            const int nlevels = levels.size();
            for (int i = 1; i < nlevels; i++) {
                auto fine   = levels[i - 1];
                auto coarse = levels[i];
                // Surface restriction accumulates with += / atomicAdd.
                zero_sbv_data(coarse->sbv);
                restrict_sbv[i - 1]->apply(fine->sbv->data()->data(), coarse->sbv->data()->data());
            }
        }

        void rebuild_contact_constraints() {
            SFEM_TRACE_SCOPE("SPMG::rebuild_contact_constraints");
            // Keep penalty SBV normals consistent with live constraint ops after NL obstacle update.
            auto fine = levels[0];
            zero_sbv_data(fine->sbv);
            contact_conds->hessian_block_diag_sym(nullptr, fine->sbv->data()->data());
            restrict_contact_constraints();
        }

        void init_discretization(const std::shared_ptr<Function> f) {
            SFEM_TRACE_SCOPE("SPMG::init_discretization");

            auto            fs             = f->space();
            auto           &ssmesh         = *f->space()->mesh();

            std::vector<int> levels = smesh::derefinement_levels(ssmesh);
            this->levels.clear();

            // Order from finest to coarsest!
            std::reverse(levels.begin(), levels.end());
            const int nlevels = levels.size();

            auto l0      = std::make_shared<Level_t>();
            l0->function = f;
            this->levels.push_back(l0);

            for (int l = 1; l < nlevels; l++) {
                auto f_prev  = this->levels.back()->function;
                auto fs_prev = f_prev->space();
                auto fs_next = fs_prev->derefine(levels[l]);

                auto li      = std::make_shared<Level_t>();
                li->function = f_prev->derefine(fs_next, true);
                this->levels.push_back(li);
            }
        }

        // The penalty of each contact row relative to the stiffness it constrains: w_i = sum_d D_id / (dim m_i),
        // D the material's diagonal at the node and m_i its surface mass (the contact force is m_i times the
        // multiplier). penalty_param is then a multiple of the local stiffness whatever the material, the
        // inertia and the mesh size; a nonlinear material's at the state the hierarchy is built at.
        SharedBuffer<T> penalty_weights() {
            auto            f    = levels[0]->function;
            auto            fs   = f->space();
            const int       bs   = fs->block_size();
            const ptrdiff_t n    = contact_conds->n_constrained_dofs();
            const auto      es   = f->execution_space();
            // What the smoothers are built from: a linear material's symmetric diagonal blocks (xx, xy, xz,
            // yy, yz, zz; in 2D xx, xy, yy), a nonlinear one's diagonal.
            const bool      blocks   = f->is_linear();
            const int       per_node = blocks ? (bs == 3 ? 6 : 3) : bs;
            auto            diag     = sfem::create_buffer<T>(fs->n_dofs() / bs * per_node, es);
            auto            x0       = sfem::create_buffer<T>(fs->n_dofs(), es);
            auto            b        = sfem::blas<T>(es);
            b->zeros(diag->size(), diag->data());
            b->zeros(x0->size(), x0->data());
            if (blocks) {
                f->hessian_block_diag_sym(x0->data(), diag->data());
            } else {
                f->hessian_diag(x0->data(), diag->data());
            }

            SharedBuffer<T> d = diag, m = contact_conds->surface_mass();
#ifdef SFEM_ENABLE_CUDA
            if (es == EXECUTION_SPACE_DEVICE) {
                d = smesh::to_host(d);
                m = smesh::to_host(m);
            }
#endif
            auto               w   = sfem::create_host_buffer<T>(n);
            const idx_t *const idx = contact_conds->node_mapping()->data();
            const T *const     dd  = d->data();
            const T *const     mm  = m->data();
            T *const           ww  = w->data();
#pragma omp parallel for
            for (ptrdiff_t i = 0; i < n; ++i) {
                const T *const di = &dd[(ptrdiff_t)idx[i] * per_node];
                T              tr = 0;
                if (!blocks) {
                    for (int c = 0; c < bs; ++c) tr += di[c];
                } else {
                    tr = bs == 3 ? di[0] + di[3] + di[5] : di[0] + di[2];
                }
                ww[i] = mm[i] > 0 ? tr / (bs * mm[i]) : T(1);
            }
#ifdef SFEM_ENABLE_CUDA
            if (es == EXECUTION_SPACE_DEVICE) return smesh::to_device(w);
#endif
            return w;
        }

        int update_contact(const T *const disp) {
            SFEM_TRACE_SCOPE("SPMG::update_contact");
            contact_conds->update(disp);
            contact_conds->update_signed_distance(disp, upper_bound->data());
            return SFEM_SUCCESS;
        }

        void init_contact() {
            SFEM_TRACE_SCOPE("SPMG::init_contact");
            contact_conds->init();
            linear_constraints_op           = contact_conds->linear_constraints_op();
            linear_constraints_op_transpose = contact_conds->linear_constraints_op_transpose();

            const ExecutionSpace es = levels[0]->function->execution_space();
            upper_bound             = sfem::create_buffer<T>(contact_conds->n_constrained_dofs(), es);
            contact_conds->signed_distance(upper_bound->data());

            const int block_size     = levels[0]->function->space()->block_size();
            const int sym_block_size = (block_size == 3 ? 6 : 3);
            const int nlevels        = levels.size();

            std::vector<std::shared_ptr<Buffer<idx_t *>>> host_sides;
            {
                auto normal_prod = sfem::create_buffer<T>(sym_block_size * contact_conds->n_constrained_dofs(), es);
                contact_conds->hessian_block_diag_sym(nullptr, normal_prod->data());

                auto fine = levels[0];
                fine->sbv = sfem::create_sparse_block_vector(contact_conds->node_mapping(es), normal_prod);

                fine->sides = contact_conds->ss_sides();
                fine->nodes = contact_conds->surface_nodes();

                host_sides.push_back(fine->sides);

#ifdef SFEM_ENABLE_CUDA
                if (EXECUTION_SPACE_DEVICE == es) {
                    fine->sbv   = to_device(fine->sbv);
                    fine->sides = smesh::to_device(fine->sides);
                }
#endif
            }

            for (int i = 1; i < nlevels; i++) {
                auto fine   = levels[i - 1];
                auto coarse = levels[i];

                auto      fine_space   = fine->function->space();
                const int level        = smesh::semistructured_level(*fine_space->mesh());
                auto      coarse_space = coarse->function->space();
                const int coarse_level =
                        coarse_space->has_semi_structured_mesh() ? smesh::semistructured_level(*coarse_space->mesh()) : 1;

                // The surface can be on any block: its faces have the type, not the space
                const auto face         = contact_conds->surface_element_type();
                const auto side_family  = face == smesh::TRISHELL3 ? smesh::TRI3 : (face == smesh::EDGESHELL2 ? smesh::EDGE2 : smesh::QUAD4);
                auto       coarse_sides = smesh::derefine_elements(side_family, level, coarse_level, host_sides[i - 1]);
                coarse->nodes = coarse_surface_nodes(fine->nodes, fine_space->mesh(), coarse_space->mesh(), coarse_sides);
                coarse->sides = coarse_sides;
                host_sides.push_back(coarse->sides);

                auto coarse_normal_prod =
                        sfem::create_buffer<T>(sym_block_size * coarse->nodes.owned->size(), sfem::MEMORY_SPACE_HOST);
                coarse->sbv = sfem::create_sparse_block_vector(coarse->nodes.owned, coarse_normal_prod);

                const ptrdiff_t n_from = fine->nodes.all->size();
                const ptrdiff_t n_to   = coarse->nodes.all->size();

                fine->count = sfem::create_host_buffer<uint16_t>(n_from);
                {
                    if (side_family == smesh::TRI3) {
                        smesh::sstri_element_node_incidence_count(
                                level, 1, fine->sides->extent(1), host_sides[i - 1]->data(), fine->count->data());
                    } else if (side_family == smesh::EDGE2) {
                        smesh::ssedge_element_node_incidence_count(
                                level, 1, fine->sides->extent(1), host_sides[i - 1]->data(), fine->count->data());
                    } else {
                        smesh::ssquad4_element_node_incidence_count(
                                level, 1, fine->sides->extent(1), host_sides[i - 1]->data(), fine->count->data());
                    }
                    if (fine->nodes.exchange) {
                        fine->nodes.exchange->scatter_add(fine->count->data(), 1);
                        fine->nodes.exchange->gather(fine->count->data(), 1);
                    }
                }

#ifdef SFEM_ENABLE_CUDA
                if (es == EXECUTION_SPACE_DEVICE) {
                    fine->count   = smesh::to_device(fine->count);
                    coarse->sides = smesh::to_device(coarse->sides);
                    coarse->sbv   = to_device(coarse->sbv);
                }
#endif

                auto sbv_rest = make_op(smesh::SurfaceRestrict<real_t>::create(level,
                                                                               face,
                                                                               n_from,
                                                                               fine->sides,
                                                                               fine->count,
                                                                               coarse_level,
                                                                               face,
                                                                               n_to,
                                                                               coarse->sides,
                                                                               es,
                                                                               sym_block_size));
                restrict_sbv.push_back(restriction_between_ranks(sbv_rest, fine->nodes, coarse->nodes, sym_block_size, es));

                auto pen_rest = make_op(smesh::SurfaceRestrict<real_t>::create(level,
                                                                               face,
                                                                               n_from,
                                                                               fine->sides,
                                                                               fine->count,
                                                                               coarse_level,
                                                                               face,
                                                                               n_to,
                                                                               coarse->sides,
                                                                               es,
                                                                               1));
                restrict_penalization.push_back(restriction_between_ranks(pen_rest, fine->nodes, coarse->nodes, 1, es));
            }
        }

        void init_solver(const std::shared_ptr<Input> &in) {
            SFEM_TRACE_SCOPE("SPMG::init_solver");

            auto                      f  = levels[0]->function;
            const enum ExecutionSpace es = f->execution_space();

            ////////////////////////////////////////////////////////////////////////////////////
            // Default/read Input parameters
            ////////////////////////////////////////////////////////////////////////////////////

            bool enable_coarse_space_preconditioner = true;
            bool enable_mixed_precision             = smesh::Env::read("SFEM_MIXED_PRECISION_SMOOTHER", true);

            bool collect_energy_norm_correction = true;
            bool coarse_solver_verbose          = smesh::Env::read("SFEM_COARSE_SOLVER_VERBOSE", false);
            bool debug                          = smesh::Env::read("SFEM_SSMGC_DEBUG", false);
            bool enable_shift                   = true;
            bool enable_line_search             = smesh::Env::read("SFEM_ENABLE_LINE_SEARCH", false);
            bool project_coarse_correction      = false;

            int SFEM_ENABLE_NL_OBSTACLE       = smesh::Env::read("SFEM_ENABLE_NL_OBSTACLE", 1);
            int coarse_linear_smoothing_steps = smesh::Env::read("SFEM_COARSE_LINEAR_SMOOTHING_STEPS", 10);
            int linear_smoothing_steps        = smesh::Env::read("SFEM_LINEAR_SMOOTHING_STEPS", 1);

            int    max_inner_it         = smesh::Env::read("SFEM_MAX_INNER_IT", 4);
            int    max_it               = smesh::Env::read("SFEM_MAX_IT", 100);
            int    nlsmooth_steps       = smesh::Env::read("SFEM_NL_SMOOTH_STEPS", 15);
            int    max_coarse_it        = smesh::Env::read("SFEM_MAX_COARSE_IT", 40000);
            real_t omega_factor         = smesh::Env::read("SFEM_OMEGA_FACTOR", 100.);
            real_t stagnation_threshold = smesh::Env::read("SFEM_STAGNATION_THRESHOLD", 0.999);

            static constexpr bool is_double = std::is_same<real_t, double>::value;

            real_t atol              = smesh::Env::read("SFEM_ATOL", is_double ? 1e-9 : 5e-7);
            real_t rtol              = smesh::Env::read("SFEM_RTOL", is_double ? 1e-8 : 5e-6);
            // Multiples of each contact node's stiffness (penalty_weights): one start and cap serve any
            // material, inertia, mesh size and precision.
            real_t max_penalty_param      = smesh::Env::read("SFEM_MAX_PENALTY_PARAM", 1e3);
            real_t penalty_param          = smesh::Env::read("SFEM_PENALTY_PARAM", 10.);
            real_t penalty_param_increase = 10;
            real_t coarse_rtol            = smesh::Env::read("SFEM_COARSE_RTOL", 1e-6);

            std::string coarse_op_type = smesh::Env::read_string(
                    "SFEM_COARSE_OP_TYPE", es == EXECUTION_SPACE_HOST ? op_type::BSR : op_type::MATRIX_FREE);
            std::string debug_folder = "debug_ssmgc";
            std::string fine_op_type = op_type::MATRIX_FREE;

            if (in) {
                if (is_root_rank(f->space()->mesh()->comm())) {
                    printf("SPMG: Reading Input\n");
                }
                in->get("atol", atol);
                in->get("rtol", rtol);
                in->get("coarse_linear_smoothing_steps", coarse_linear_smoothing_steps);
                in->get("coarse_op_type", coarse_op_type);
                in->get("coarse_solver_verbose", coarse_solver_verbose);
                in->get("collect_energy_norm_correction", collect_energy_norm_correction);
                in->get("debug", debug);
                in->get("debug_folder", debug_folder);
                in->get("enable_coarse_space_preconditioner", enable_coarse_space_preconditioner);
                in->get("enable_line_search", enable_line_search);
                in->get("enable_mixed_precision", enable_mixed_precision);
                in->get("enable_shift", enable_shift);
                in->get("enable_nl_obstacle", SFEM_ENABLE_NL_OBSTACLE);
                in->get("fine_op_type", fine_op_type);
                in->get("linear_smoothing_steps", linear_smoothing_steps);
                in->get("max_inner_it", max_inner_it);
                in->get("max_it", max_it);
                in->get("max_penalty_param", max_penalty_param);
                in->get("penalty_param", penalty_param);
                in->get("nlsmooth_steps", nlsmooth_steps);
                in->get("penalty_param_increase", penalty_param_increase);
                in->get("project_coarse_correction", project_coarse_correction);
                in->get("max_coarse_it", max_coarse_it);
                in->get("coarse_rtol", coarse_rtol);
                in->get("stagnation_threshold", stagnation_threshold);
            }

            ////////////////////////////////////////////////////////////////////////////////////

            auto      fs             = f->space();
            const int nlevels        = levels.size();
            const int block_size     = fs->block_size();
            const int sym_block_size = (block_size == 3 ? 6 : 3);

            // Assembled BSR is serial-only. MPI coarse contact must be matrix-free so the
            // coarse solver is ParallelCG with allocation-sized (owned+ghost) buffers.
            if (fs->mesh()->comm() && fs->mesh()->comm()->size() > 1) {
                if (coarse_op_type == op_type::BSR) {
                    coarse_op_type = op_type::MATRIX_FREE;
                }
            }

            const bool nonlinear = !f->is_linear();
            if (nonlinear) {
                coarse_op_type = op_type::MATRIX_FREE;
                fine_op_type   = op_type::MATRIX_FREE;
            }

            std::vector<std::shared_ptr<Operator<real_t>>>               operators;
            std::vector<std::shared_ptr<MatrixFreeLinearSolver<real_t>>> smoothers_or_solver;
            std::vector<SharedBuffer<real_t>>                            jacobi_block6(nlevels);
            std::vector<SharedBuffer<real_t>>                            jacobi_scratch3(nlevels);

            auto fill_jacobi_diag = [&](const int li, const std::shared_ptr<Function> &fi) {
                auto fsi          = fi->space();
                jacobi_block6[li] = sfem::create_buffer<real_t>(fsi->n_dofs() / fsi->block_size() * sym_block_size, es);
                if (nonlinear) {
                    jacobi_scratch3[li] = sfem::create_buffer<real_t>(fsi->n_dofs(), es);
                    auto x0             = sfem::create_buffer<real_t>(fsi->n_dofs(), es);
                    auto b              = sfem::blas<real_t>(es);
                    b->zeros(x0->size(), x0->data());
                    refill_block_jacobi_diag(fi, x0->data(), jacobi_block6[li], jacobi_scratch3[li], es);
                } else {
                    fi->hessian_block_diag_sym(nullptr, jacobi_block6[li]->data());
                }
            };

            for (int i = 0; i < nlevels - 1; i++) {
                auto fi        = levels[i]->function;
                auto fsi       = fi->space();
                auto linear_op = sfem::create_linear_operator(fine_op_type.c_str(), fi, nullptr, es);
                if (!linear_op) SFEM_ERROR("SSMGC: no operator of format %s\n", fine_op_type.c_str());
                operators.push_back(linear_op);

                if (block_size == 3) {
                    auto mask = sfem::create_buffer<mask_t>(mask_count(fsi->n_dofs()), es);

                    fi->constraints_mask(mask->data());
                    fill_jacobi_diag(i, fi);

                    std::shared_ptr<sfem::Operator<real_t>> sj;
                    if (enable_mixed_precision) {
                        sj = sfem::create_mixed_precision_shiftable_block_sym_jacobi<real_t, float>(
                                fsi->block_size(), jacobi_block6[i], mask, es);
                    } else {
                        sj = sfem::create_shiftable_block_sym_jacobi(fsi->block_size(), jacobi_block6[i], mask, es);
                    }

                    auto smoother = sfem::create_stationary<real_t>(linear_op, sj, es);
                    if (i == 0) {
                        smoother->set_max_it(linear_smoothing_steps);
                        smoother->use_arg_as_first_residual = true;
                    } else {
                        smoother->set_max_it(coarse_linear_smoothing_steps);
                    }
                    smoothers_or_solver.push_back(smoother);
                } else {
                    auto smoother     = sfem::create_cg<real_t>(linear_op, es);
                    smoother->verbose = false;
                    smoother->set_max_it(i == 0 ? linear_smoothing_steps : coarse_linear_smoothing_steps);
                    smoothers_or_solver.push_back(smoother);
                }
            }

            // ----------------------------------
            // Coarse level
            // ----------------------------------

            auto f_coarse  = levels.back()->function;
            auto linear_op = sfem::create_linear_operator(coarse_op_type.c_str(), f_coarse, nullptr, es);
            if (!linear_op) SFEM_ERROR("SSMGC: no operator of format %s\n", coarse_op_type.c_str());
            operators.push_back(linear_op);

            // Coarse-grid solver: CG, distributed under MPI, on the coarse operator.
            // Both get the same block-Jacobi PC so the coarse correction matches serial rates.
            std::shared_ptr<sfem::Operator<real_t>> sj_coarse;
            if (enable_coarse_space_preconditioner && block_size == 3) {
                auto fs_coarse = f_coarse->space();
                fill_jacobi_diag(nlevels - 1, f_coarse);

                auto mask = sfem::create_buffer<mask_t>(mask_count(fs_coarse->n_dofs()), es);
                f_coarse->constraints_mask(mask->data());

                if (enable_mixed_precision) {
                    sj_coarse = sfem::create_mixed_precision_shiftable_block_sym_jacobi<real_t, float>(
                            fs_coarse->block_size(), jacobi_block6[nlevels - 1], mask, es);
                } else {
                    sj_coarse = sfem::create_shiftable_block_sym_jacobi(
                            fs_coarse->block_size(), jacobi_block6[nlevels - 1], mask, es);
                }
            }

            // Distributed where the coarse operator is (ConjugateGradient::set_op).
            std::shared_ptr<sfem::MatrixFreeLinearSolver<real_t>> coarse_solver;
            {
                auto cg = sfem::create_cg<real_t>(linear_op, es);
                cg->set_max_it(max_coarse_it);
                cg->verbose = coarse_solver_verbose;
                cg->set_rtol(coarse_rtol);
                if (sj_coarse) {
                    cg->set_preconditioner_op(sj_coarse);
                }
                coarse_solver = cg;
            }

            smoothers_or_solver.push_back(coarse_solver);

            if (is_root_rank(fs->mesh()->comm())) {
                for (int i = 0; i < nlevels; i++) {
                    auto s = levels[i]->function->space();
                    printf("%d) \tL=%d\n", i, s->has_semi_structured_mesh() ? smesh::semistructured_level(*s->mesh()) : 1);

                    levels[i]->function->describe(std::cout);
                }
            }

            mg = std::make_shared<ShiftedPenaltyMultigrid<real_t>>();

            {
                SFEM_TRACE_SCOPE("create_ssgmg::construct");
                // Construct actual multigrid

                // A transfer, then the constrained dofs of the space it maps into zeroed.
                auto restriction_between = [&](const int fine, const int coarse) {
                    return sfem::create_constrained_transfer(
                            sfem::create_hierarchical_restriction(
                                    levels[fine]->function->space(), levels[coarse]->function->space(), es),
                            levels[coarse]->function,
                            levels[fine]->function->space()->n_dofs(),
                            es);
                };
                auto prolongation_between = [&](const int coarse, const int fine) {
                    return sfem::create_constrained_transfer(
                            sfem::create_hierarchical_prolongation(
                                    levels[coarse]->function->space(), levels[fine]->function->space(), es),
                            levels[fine]->function,
                            levels[coarse]->function->space()->n_dofs(),
                            es);
                };

                auto restriction = restriction_between(0, 1);

                mg->add_level(operators[0], smoothers_or_solver[0], nullptr, restriction);

                // ----------------------------------
                // Intermediate levels
                // ----------------------------------
                for (int i = 1; i < nlevels - 1; i++) {
                    auto restriction  = restriction_between(i, i + 1);
                    auto prolongation = prolongation_between(i, i - 1);

                    mg->add_level(operators[i], smoothers_or_solver[i], prolongation, restriction);
                }

                auto prolongation = prolongation_between(nlevels - 1, nlevels - 2);

                // ----------------------------------
                // Coarse level
                // ----------------------------------
                mg->add_level(operators.back(), smoothers_or_solver.back(), prolongation, nullptr);
            }

#ifdef SFEM_ENABLE_CUDA
            if (es == EXECUTION_SPACE_DEVICE) {
                // FIXME this should not be here!
                mg->blas() = GPUBLAS<real_t>::create();
                GPUShiftedPenaltyKernels<real_t>::build(mg->impl());
            } else
#endif
            {
                mg->default_init();
            }

            mg->set_nodal_block_size(block_size);
            for (int i = 0; i < nlevels; i++) {
                auto                             mesh = levels[i]->function->space()->mesh();
                std::shared_ptr<smesh::Exchange> ex;
                if (mesh && mesh->is_distributed() && mesh->comm() && mesh->comm()->size() > 1) {
                    ex = smesh::Exchange::create_nodal(mesh, smesh::Exchange::ExchangeScope::GhostsAndAura);
                }
                mg->add_level_exchange(ex);
                auto f = levels[i]->function;
                if (es == EXECUTION_SPACE_HOST && f->team_constraints_supported()) {
                    mg->add_level_apply_zero_constraints([f](real_t *const x) { f->apply_zero_constraints(x); },
                                                         [f](const Team &team, real_t *const x) { f->team_apply_zero_constraints(team, x); },
                                                         [f] { return f->team_prepare_constraints(); });
                } else {
                    mg->add_level_apply_zero_constraints([f](real_t *const x) { f->apply_zero_constraints(x); });
                }
            }

            if (nonlinear) {
                auto f0  = levels[0]->function;
                auto fs0 = f0->space();
                mg->set_eval_material_residual([f0](const real_t *const x, real_t *const r) { f0->gradient(x, r); });

                std::vector<SharedBuffer<real_t>> nl_state(nlevels);
                std::vector<char>                 use_prefix(nlevels, 0);
                use_prefix[0] = 1;
                for (int i = 1; i < nlevels; ++i) {
                    auto fi = levels[i]->function;
                    if (hierarchical_state_is_prefix(fs0, fi->space())) {
                        use_prefix[i] = 1;
                    } else {
                        nl_state[i] = sfem::create_buffer<real_t>(fi->space()->n_dofs(), es);
                    }
                }

                for (int i = 0; i < nlevels; ++i) {
                    auto       fi     = levels[i]->function;
                    auto       st     = nl_state[i];
                    const bool prefix = use_prefix[i] != 0;
                    mg->set_apply_jacobian(i,
                                           [fi, st, prefix](const real_t *const x_lin, const real_t *const h, real_t *const y) {
                                               const real_t *x = (prefix || !st) ? x_lin : st->data();
                                               fi->apply(x, h, y);
                                           });
                }

                auto level_fns = levels;
                mg->set_linearize([level_fns, jacobi_block6, jacobi_scratch3, nl_state, use_prefix, fs0, nlevels, es](
                                          const real_t *const x_fine) {
                    for (int l = 0; l < nlevels; ++l) {
                        auto          fi = level_fns[l]->function;
                        const real_t *x  = x_fine;
                        if (!use_prefix[l] && nl_state[l]) {
                            inject_fine_state(fs0, fi->space(), x_fine, nl_state[l]->data(), es);
                            x = nl_state[l]->data();
                        }
                        fi->update(x);
                        refill_block_jacobi_diag(fi, x, jacobi_block6[l], jacobi_scratch3[l], es);
                    }
                });
            }

            // ----------------------------------
            // Contact
            // ----------------------------------

            mg->set_upper_bound(upper_bound);
            mg->set_constraints_op(linear_constraints_op, linear_constraints_op_transpose);
            mg->set_penalty_weights(penalty_weights());

            auto fine = levels[0];
            mg->add_level_constraint_op_x_op(fine->sbv);

            auto fine_sides   = contact_conds->ss_sides();
            auto fine_mapping = contact_conds->node_mapping();

            for (int i = 1; i < nlevels; i++) {
                auto fine   = levels[i - 1]->function;
                auto coarse = levels[i];

                mg->add_level_constraint_op_x_op(coarse->sbv);

                assert(size_t(i - 1) < restrict_penalization.size());
                mg->add_constraints_restriction(restrict_penalization[i - 1]);
                mg->add_constraints_block_restriction(restrict_sbv[i - 1]);
            }

            ////////////////////////////////////////////////////////////////////////////////////
            // The `debug` key (SFEM_SSMGC_DEBUG): the per-inner-iteration log and the vector NaN traps,
            // which scan every vector each iteration (with a device-to-host copy on the GPU). The norms
            // are trapped either way.
            mg->set_debug(debug);
            mg->enable_line_search(enable_line_search);
            mg->set_max_it(max_it);
            mg->set_max_inner_it(max_inner_it);
            mg->set_max_penalty_param(max_penalty_param);
            mg->set_penalty_param(penalty_param);
            mg->set_atol(atol);
            mg->set_rtol(rtol);
            mg->collect_energy_norm_correction(collect_energy_norm_correction);
            mg->set_enable_shift(enable_shift);
            mg->set_penalty_param_increase(penalty_param_increase);
            mg->set_nlsmooth_steps(nlsmooth_steps);
            mg->set_omega_factor(omega_factor);
            mg->set_stagnation_threshold(stagnation_threshold);

            if (SFEM_ENABLE_NL_OBSTACLE) {
                mg->set_update_constraints([that = this](const T *const disp) {
                    SFEM_TRACE_SCOPE("SSMGC::update_constraints");
                    that->update_contact(disp);
                    that->rebuild_contact_constraints();
                });
            }
        }

        void init(const std::shared_ptr<Function>         &f,
                  const std::shared_ptr<ContactConditions> contact_conds,
                  const std::shared_ptr<Input>            &in) {
            this->contact_conds = contact_conds;
            init_discretization(f);
            init_contact();
            restrict_contact_constraints();
            init_solver(in);
        }
    };

    template <typename T>
    SSMGC<T>::~SSMGC() = default;

    template <typename T>
    SSMGC<T>::SSMGC() : impl_(std::make_unique<Impl>()) {}

    template <typename T>
    std::shared_ptr<SSMGC<T>> SSMGC<T>::create(const std::shared_ptr<Function>         &f,
                                               const std::shared_ptr<ContactConditions> contact_conds,
                                               const std::shared_ptr<Input>            &in) {
        auto ret = std::make_shared<SSMGC<T>>();
        ret->impl_->init(f, contact_conds, in);
        if (is_root_rank(f->space()->mesh()->comm())) {
            int ll = 0;
            for (auto l : ret->impl_->levels) {
                std::cout << "-----------------------\n";
                std::cout << "level " << ll++ << "\n";
                l->print();
            }
        }
        // ret->impl_->mg = create_ssmgc(f, contact_conds, in);
        return ret;
    }

    template <typename T>
    int SSMGC<T>::apply(const T *const rhs, T *const x) {
        return impl_->mg->apply(rhs, x);
    }

    template <typename T>
    int SSMGC<T>::iterations() const {
        return impl_->mg->iterations();
    }

    template <typename T>
    void SSMGC<T>::set_residual_atol(const T val) {
        impl_->mg->set_residual_atol(val);
    }

    template <typename T>
    void SSMGC<T>::set_curvature(const SharedBuffer<T> &blocks) {
        impl_->mg->set_fine_blocks(blocks);
    }

    template <typename T>
    void SSMGC<T>::apply_curvature(const T *const x, T *const y) {
        impl_->mg->apply_fine_blocks(x, y);
    }

    template <typename T>
    int SSMGC<T>::update(const T *const disp) {
        const int err = impl_->update_contact(disp);
        if (err != SFEM_SUCCESS) {
            return err;
        }
        impl_->rebuild_contact_constraints();
        return SFEM_SUCCESS;
    }

    template <typename T>
    std::ptrdiff_t SSMGC<T>::rows() const {
        return impl_->mg->rows();
    }

    template <typename T>
    std::ptrdiff_t SSMGC<T>::cols() const {
        return impl_->mg->cols();
    }

    template <typename T>
    ExecutionContext SSMGC<T>::execution_context() const {
        return impl_->mg->execution_space();
    }

    template class SSMGC<real_t>;

    std::shared_ptr<SSMGC<real_t>> create_ssmgc(const std::shared_ptr<Function>         &f,
                                                const std::shared_ptr<ContactConditions> contact_conds,
                                                const std::shared_ptr<Input>            &in) {
        return SSMGC<real_t>::create(f, contact_conds, in);
    }
}  // namespace sfem
