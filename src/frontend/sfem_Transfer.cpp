#include "sfem_Transfer.hpp"

#include "sfem_Function.hpp"
#include "sfem_FunctionSpace.hpp"
#include "sfem_TeamOperator.hpp"
#include "smesh_exchange.hpp"
#include "smesh_prolongation.hpp"
#include "smesh_restrict.hpp"
#include "smesh_restriction.hpp"
#include "smesh_semistructured.hpp"
#include "smesh_sshex8.hpp"
#include "smesh_sshex8_prolongation.hpp"
#include "smesh_sshex8_restriction.hpp"
#include "smesh_ssquad4.hpp"
#include "smesh_ssquad4_prolongation.hpp"
#include "smesh_sstet4.hpp"
#include "smesh_sstet4_prolongation.hpp"

#ifdef SFEM_ENABLE_CUDA
#include "smesh_device_buffer.hpp"
#include "smesh_sshex8_prolongation.cuh"
#include "smesh_sshex8_restriction.cuh"
#include "smesh_tet4_prolongation_restriction.cuh"

#include "sstet4_transfer_cuda.hpp"
#endif

#include "sstet4_transfer.hpp"

#include <cassert>

namespace sfem {

    namespace {

        smesh::ElemType transfer_source_family(const smesh::ElemType type) {
            return smesh::is_semistructured_type(type) ? smesh::ss_source_family(type) : type;
        }

        smesh::ElemType ss_block_family(const Mesh &mesh, const size_t b) {
            return smesh::ss_source_family(mesh.element_type(static_cast<smesh::block_idx_t>(b)));
        }

        bool ss_all_of_family(const Mesh &mesh, const smesh::ElemType family) {
            for (size_t b = 0; b < mesh.n_blocks(); ++b) {
                if (ss_block_family(mesh, b) != family) {
                    return false;
                }
            }
            return true;
        }

        bool ss_all_hex_family(const Mesh &mesh) { return ss_all_of_family(mesh, smesh::HEX8); }

        void assert_supported_ss_transfer_meshes(const Mesh &from, const Mesh &to) {
            if (from.n_blocks() != to.n_blocks()) {
                SFEM_ERROR("hierarchical transfer: from/to n_blocks mismatch (%zu vs %zu)\n", from.n_blocks(), to.n_blocks());
            }

            bool has_hex  = false;
            bool has_tet  = false;
            bool has_quad = false;
            for (size_t b = 0; b < from.n_blocks(); ++b) {
                const auto bid       = static_cast<smesh::block_idx_t>(b);
                const auto from_type = from.element_type(bid);
                const auto to_type   = to.element_type(bid);
                if (!smesh::is_semistructured_type(to_type)) {
                    SFEM_ERROR("hierarchical transfer: to-mesh block %zu is not semistructured (type %s)\n",
                               b,
                               smesh::type_to_string(to_type));
                }

                const auto from_family = transfer_source_family(from_type);
                const auto to_family   = smesh::ss_source_family(to_type);
                if (from_family != to_family) {
                    SFEM_ERROR("hierarchical transfer: from/to block %zu family mismatch (%s vs %s)\n",
                               b,
                               smesh::type_to_string(from_type),
                               smesh::type_to_string(to_type));
                }

                if (to_family != smesh::HEX8 && to_family != smesh::QUAD4 && to_family != smesh::TET4) {
                    SFEM_ERROR("hierarchical transfer: SS family %s is not implemented\n", smesh::type_to_string(to_family));
                }

                has_hex |= to_family == smesh::HEX8;
                has_tet |= to_family == smesh::TET4;
                has_quad |= to_family == smesh::QUAD4;
            }

            if (has_quad && (has_hex || has_tet)) {
                SFEM_ERROR("hierarchical transfer: mixed SS families with QUAD are not implemented\n");
            }
        }

        ptrdiff_t transfer_nelements(const std::shared_ptr<Mesh> &mesh, const std::shared_ptr<Mesh::Block> &block) {
            if (!block) {
                return 0;
            }
            return mesh_is_mpi(mesh) ? block->n_elements_owned() : block->n_elements();
        }

        // Every owned fine node is incident to an owned macro (Restrict dual). Assignment
        // interpolant must not scatter_add: neighbor writes of the same node can disagree
        // when coarse ghosts are incomplete, and averaging then corrupts the owner value.
        // The coarse vector's ghost and aura entries are gathered first, on a distributed mesh.

        // The host prolongation: `kernels`, the smesh _team kernels run by every thread of the
        // region, once the team's leader has gathered the coarse vector.
        std::shared_ptr<Operator<real_t>> host_prolongation(const std::shared_ptr<FunctionSpace>                     &from_space,
                                                            const std::shared_ptr<FunctionSpace>                     &to_space,
                                                            std::function<void(const real_t *const, real_t *const)> kernels) {
            auto                             from_mesh = from_space->mesh();
            std::shared_ptr<smesh::Exchange> ex;
            if (mesh_is_mpi(from_mesh)) {
                ex = smesh::Exchange::create_nodal(from_mesh, smesh::Exchange::ExchangeScope::GhostsAndAura);
            }
            const int bs = from_space->block_size();
            return make_team_lambda_op<real_t>(to_space->n_dofs(),
                                               from_space->n_dofs(),
                                               mesh_is_mpi(to_space->mesh()),
                                               [=](const Team &team, const real_t *const from, real_t *const to) {
                                                   if (ex) {
                                                       if (team.leader()) ex->gather(const_cast<real_t *>(from), bs);
                                                       team.barrier();
                                                   }
                                                   kernels(from, to);
                                               });
        }

        // A coarse mesh of level 1 may be of TET4 elements, whose nodes are in the same order.
        SSTet4Transfer tet_transfer(const FunctionSpace &coarse, const FunctionSpace &fine) {
            return sstet4_transfer(coarse.has_semi_structured_mesh() ? smesh::semistructured_level(*coarse.mesh()) : 1,
                                   smesh::semistructured_level(*fine.mesh()));
        }

        std::shared_ptr<Operator<real_t>> host_tet_restriction(const std::shared_ptr<FunctionSpace> &fine,
                                                               const std::shared_ptr<FunctionSpace> &coarse) {
            assert_supported_ss_transfer_meshes(*coarse->mesh(), *fine->mesh());
            const int  bs        = fine->block_size();
            const auto transfer  = tet_transfer(*coarse, *fine);
            const auto incidence = smesh::Restrict<real_t>::create(fine->mesh(), coarse->mesh(), EXECUTION_SPACE_HOST, bs)
                                           ->element_to_node_incidence_count();
            // Between ranks as smesh::Restrict: the fine vector complete, then the sums of every rank's elements.
            std::shared_ptr<smesh::Exchange> from, to;
            const auto                       scope = smesh::Exchange::ExchangeScope::GhostsAndAura;
            if (mesh_is_mpi(fine->mesh())) from = smesh::Exchange::create_nodal(fine->mesh(), scope);
            if (mesh_is_mpi(coarse->mesh())) to = smesh::Exchange::create_nodal(coarse->mesh(), scope);
            return make_team_lambda_op<real_t>(
                    fine->n_dofs(),
                    coarse->n_dofs(),
                    mesh_is_mpi(coarse->mesh()),
                    [=](const Team &team, const real_t *const x, real_t *const y) {
                        if (from) {
                            if (team.leader() && from->gather(const_cast<real_t *>(x), bs) != SFEM_SUCCESS) {
                                SFEM_ERROR("hierarchical restriction: the fine vector's exchange failed\n");
                            }
                            team.barrier();
                        }
                        for (size_t b = 0; b < fine->mesh()->n_blocks(); ++b) {
                            const auto block = fine->mesh()->block(b);
                            sstet4_restrict_team(transfer,
                                                 transfer_nelements(fine->mesh(), block),
                                                 coarse->mesh()->block(b)->elements()->data(),
                                                 block->elements()->data(),
                                                 incidence->data(),
                                                 bs,
                                                 x,
                                                 y);
                        }
                        if (to) {
                            if (team.leader() &&
                                (to->scatter_add(y, bs) != SFEM_SUCCESS || to->gather(y, bs) != SFEM_SUCCESS)) {
                                SFEM_ERROR("hierarchical restriction: the coarse vector's exchange failed\n");
                            }
                            team.barrier();
                        }
                    });
        }

#ifdef SFEM_ENABLE_CUDA
        std::shared_ptr<Operator<real_t>> device_prolongation(const std::shared_ptr<FunctionSpace>    &from_space,
                                                              const std::shared_ptr<Operator<real_t>> &op) {
            if (mesh_is_mpi(from_space->mesh())) {
                SFEM_ERROR("create_hierarchical_prolongation: distributed DEVICE apply is not implemented\n");
            }
            return op;
        }

        /// The transfers between two levels of semi-structured tetrahedra on the device.
        struct DeviceTetTransfer {
            std::shared_ptr<FunctionSpace> coarse, fine;
            int                            fine_nxe{0};
            SharedBuffer<int>              nodes;
            SharedBuffer<real_t>           weights;
            SharedBuffer<uint16_t>         incidence;  // for the restriction
            void                          *stream{nullptr};

            DeviceTetTransfer(const std::shared_ptr<FunctionSpace> &coarse_space,
                              const std::shared_ptr<FunctionSpace> &fine_space,
                              void *const                           on_stream)
                : coarse(coarse_space), fine(fine_space), stream(on_stream) {
                if (mesh_is_mpi(coarse->mesh()) || mesh_is_mpi(fine->mesh())) {
                    SFEM_ERROR("hierarchical transfer: distributed DEVICE apply is not implemented\n");
                }
                const auto transfer = tet_transfer(*coarse, *fine);
                fine_nxe            = transfer.fine_nxe;
                nodes               = smesh::to_device(transfer.nodes);
                weights             = smesh::to_device(transfer.weights);
            }

            void count_incidence() {
                const auto &mesh  = *fine->mesh();
                auto        count = create_host_buffer<uint16_t>(mesh.n_nodes());
                for (size_t b = 0; b < mesh.n_blocks(); ++b) {
                    const auto rows = mesh.block(b)->elements();
                    for (int i = 0; i < fine_nxe; ++i) {
                        for (ptrdiff_t e = 0; e < mesh.block(b)->n_elements(); ++e) count->data()[rows->data()[i][e]]++;
                    }
                }
                incidence = smesh::to_device(count);
            }

            void prolongate(const real_t *const from, real_t *const to) const {
                SFEM_TRACE_SCOPE("cu_sstet4_prolongate");
                for (size_t b = 0; b < fine->mesh()->n_blocks(); ++b) {
                    const auto block = fine->mesh()->block(b);
                    cu_sstet4_prolongate(block->n_elements(),
                                         fine_nxe,
                                         nodes->data(),
                                         weights->data(),
                                         coarse->mesh()->block(b)->device_elements_SoA()->data(),
                                         block->device_elements_SoA()->data(),
                                         fine->block_size(),
                                         smesh::TypeToEnum<real_t>::value(),
                                         from,
                                         to,
                                         stream);
                }
            }

            void restrict_to_coarse(const real_t *const from, real_t *const to) const {
                SFEM_TRACE_SCOPE("cu_sstet4_restrict");
                for (size_t b = 0; b < fine->mesh()->n_blocks(); ++b) {
                    const auto block = fine->mesh()->block(b);
                    cu_sstet4_restrict(block->n_elements(),
                                       fine_nxe,
                                       nodes->data(),
                                       weights->data(),
                                       coarse->mesh()->block(b)->device_elements_SoA()->data(),
                                       block->device_elements_SoA()->data(),
                                       incidence->data(),
                                       fine->block_size(),
                                       smesh::TypeToEnum<real_t>::value(),
                                       from,
                                       to,
                                       stream);
                }
            }
        };
#endif

    }  // namespace

    SharedBuffer<idx_t> create_edge_idx(CRSGraph &crs_graph) {
        const ptrdiff_t rows        = crs_graph.n_nodes();
        auto            p2_vertices = create_host_buffer<idx_t>(crs_graph.nnz());

        smesh::build_p1_to_p2_edge_map(rows, crs_graph.rowptr()->data(), crs_graph.colidx()->data(), p2_vertices->data());

        return p2_vertices;
    }

    std::shared_ptr<CRSGraph> create_derefined_crs_graph(FunctionSpace &space) {
        auto et        = (smesh::ElemType)space.element_type();
        auto coarse_et = macro_base_elem(et);
        auto crs_graph = space.mesh()->create_node_to_node_graph(static_cast<smesh::ElemType>(coarse_et));
        return crs_graph;
    }

    bool mesh_is_mpi(const std::shared_ptr<Mesh> &mesh) {
        return mesh && mesh->is_distributed() && mesh->comm() && mesh->comm()->size() > 1;
    }

    std::shared_ptr<Operator<real_t>> create_hierarchical_prolongation(const std::shared_ptr<FunctionSpace> &from_space,
                                                                       const std::shared_ptr<FunctionSpace> &to_space,
                                                                       const ExecutionContext               &context) {
        const ExecutionSpace es      = context.space();
        const bool           to_ss   = to_space->has_semi_structured_mesh();
        const bool           from_ss = from_space->has_semi_structured_mesh();
        if (to_ss) {
            assert_supported_ss_transfer_meshes(*from_space->mesh(), *to_space->mesh());
        }
        if (!to_ss && to_space->mesh()->n_blocks() > 1) {
            SFEM_ERROR("create_hierarchical_prolongation: unstructured multi-block is not implemented\n");
        }

#ifdef SFEM_ENABLE_CUDA
        if (EXECUTION_SPACE_DEVICE == es) {
            if (to_ss) {
                if (ss_all_of_family(*to_space->mesh(), smesh::TET4)) {
                    auto transfer = std::make_shared<DeviceTetTransfer>(from_space, to_space, context.stream());
                    return make_op<real_t>(
                            to_space->n_dofs(),
                            from_space->n_dofs(),
                            [transfer](const real_t *const from, real_t *const to) { transfer->prolongate(from, to); },
                            context);
                }
                if (!ss_all_hex_family(*to_space->mesh())) {
                    SFEM_ERROR("create_hierarchical_prolongation: DEVICE SS transfer is implemented for meshes of the HEX or the TET family\n");
                }
                if (from_ss) {
                    return device_prolongation(from_space, make_op<real_t>(
                                    to_space->n_dofs(),
                                    from_space->n_dofs(),
                                    [=](const real_t *const from, real_t *const to) {
                                        SFEM_TRACE_SCOPE("cu_sshex8_prolongate");

                                        auto     &from_ssm   = *from_space->mesh();
                                        auto     &to_ssm     = *to_space->mesh();
                                        const int to_level   = smesh::semistructured_level(to_ssm);
                                        const int from_level = smesh::semistructured_level(from_ssm);

                                        for (size_t b = 0; b < from_ssm.n_blocks(); ++b) {
                                            auto            from_b = from_ssm.block(b);
                                            auto            to_b   = to_ssm.block(b);
                                            const ptrdiff_t ne     = from_b->n_elements();
                                            if (ne == 0) {
                                                continue;
                                            }
                                            auto from_els = from_b->device_elements_SoA();
                                            auto to_els   = to_b->device_elements_SoA();
                                            if (from_els->mem_space() != smesh::MEMORY_SPACE_DEVICE ||
                                                to_els->mem_space() != smesh::MEMORY_SPACE_DEVICE) {
                                                SFEM_ERROR("Elements are not on the device");
                                            }
                                            smesh::cu_sshex8_prolongate(ne,
                                                                        from_level,
                                                                        1,
                                                                        from_els->data(),
                                                                        to_level,
                                                                        1,
                                                                        to_els->data(),
                                                                        from_space->block_size(),
                                                                        smesh::SMESH_DEFAULT,
                                                                        1,
                                                                        from,
                                                                        smesh::SMESH_DEFAULT,
                                                                        1,
                                                                        to,
                                                                        context.stream());
                                        }
                                    },
                                    context));
                }

                return device_prolongation(from_space, make_op<real_t>(
                                                               to_space->n_dofs(),
                                                               from_space->n_dofs(),
                                                               [=](const real_t *const from, real_t *const to) {
                                                                   SFEM_TRACE_SCOPE("cu_sshex8_hierarchical_prolongation");

                                                                   auto     &ssm   = *to_space->mesh();
                                                                   const int level = smesh::semistructured_level(ssm);
                                                                   for (size_t b = 0; b < ssm.n_blocks(); ++b) {
                                                                       auto            to_b = ssm.block(b);
                                                                       const ptrdiff_t ne   = to_b->n_elements();
                                                                       if (ne == 0) {
                                                                           continue;
                                                                       }
                                                                       auto elements = to_b->device_elements_SoA();
                                                                       if (elements->mem_space() != smesh::MEMORY_SPACE_DEVICE) {
                                                                           SFEM_ERROR("Elements are not on the device");
                                                                       }
                                                                       smesh::cu_sshex8_hierarchical_prolongation(
                                                                               level,
                                                                               ne,
                                                                               elements->data(),
                                                                               from_space->block_size(),
                                                                               smesh::SMESH_DEFAULT,
                                                                               1,
                                                                               from,
                                                                               smesh::SMESH_DEFAULT,
                                                                               1,
                                                                               to,
                                                                               context.stream());
                                                                   }
                                                               },
                                                               context));
            }

            if (to_space->mesh()->n_blocks() != 1) {
                SFEM_ERROR("create_hierarchical_prolongation: DEVICE unstructured multi-block is not implemented\n");
            }

            auto elements = to_space->mesh()->block(0)->device_elements_SoA();

            const ptrdiff_t n_elements = to_space->mesh()->n_elements(0);
            return device_prolongation(from_space, make_op<real_t>(
                            to_space->n_dofs(),
                            from_space->n_dofs(),
                            [=](const real_t *const from, real_t *const to) {
                                SFEM_TRACE_SCOPE("smesh::cu_macrotet4_to_tet4_prolongation_element_based");

                                smesh::cu_macrotet4_to_tet4_prolongation_element_based(n_elements,
                                                                                       elements->data(),
                                                                                       from_space->block_size(),
                                                                                       smesh::SMESH_DEFAULT,
                                                                                       1,
                                                                                       from,
                                                                                       smesh::SMESH_DEFAULT,
                                                                                       1,
                                                                                       to,
                                                                                       context.stream());
                            },
                            context));

        } else
#endif
        {
            if (to_ss) {
                if (!from_ss) {
                    auto       from_mesh = from_space->mesh();
                    const bool mpi_from =
                            from_mesh && from_mesh->is_distributed() && from_mesh->comm() && from_mesh->comm()->size() > 1;
                    if (mpi_from && ss_all_hex_family(*to_space->mesh())) {
                        return host_prolongation(from_space, to_space, [=](const real_t *const from, real_t *const to) {
                                            auto     &from_m   = *from_space->mesh();
                                            auto     &to_ssm   = *to_space->mesh();
                                            const int to_level = smesh::semistructured_level(to_ssm);
                                            for (size_t b = 0; b < to_ssm.n_blocks(); ++b) {
                                                auto            from_b  = from_m.block(b);
                                                auto            to_b    = to_ssm.block(b);
                                                const ptrdiff_t ne_from = transfer_nelements(from_space->mesh(), from_b);
                                                const ptrdiff_t ne_to   = transfer_nelements(to_space->mesh(), to_b);
                                                const ptrdiff_t ne      = ne_from < ne_to ? ne_from : ne_to;
                                                if (ne == 0) {
                                                    continue;
                                                }
                                                idx_t *from_sshex[8];
                                                smesh::hex8_elements_as_sshex8_level1(from_b->elements()->data(), from_sshex);
                                                smesh::sshex8_prolongate_team(ne,
                                                                         1,
                                                                         1,
                                                                         from_sshex,
                                                                         to_level,
                                                                         1,
                                                                         to_b->elements()->data(),
                                                                         from_space->block_size(),
                                                                         from,
                                                                         to);
                                            }
                                        });
                    }

                    return host_prolongation(from_space, to_space, [=](const real_t *const from, real_t *const to) {
                                        auto     &ssm   = *to_space->mesh();
                                        const int level = smesh::semistructured_level(ssm);
                                        for (size_t b = 0; b < ssm.n_blocks(); ++b) {
                                            auto            to_b = ssm.block(b);
                                            const ptrdiff_t ne   = transfer_nelements(to_space->mesh(), to_b);
                                            if (ne == 0) {
                                                continue;
                                            }
                                            const auto fam = ss_block_family(ssm, b);
                                            if (fam == smesh::HEX8) {
                                                smesh::sshex8_hierarchical_prolongation_team(
                                                        level, ne, to_b->elements()->data(), from_space->block_size(), from, to);
                                            } else if (fam == smesh::QUAD4) {
                                                smesh::ssquad4_hierarchical_prolongation_team(
                                                        level, ne, to_b->elements()->data(), from_space->block_size(), from, to);
                                            } else {
                                                smesh::sstet4_hierarchical_prolongation_team(
                                                        level, ne, to_b->elements()->data(), from_space->block_size(), from, to);
                                            }
                                        }
                                    });
                }

                // Homogeneous HEX SS level 1 is converted to unstructured HEX8 in
                // FunctionSpace::derefine, so that case never takes SS-to-SS at from_level == 1.
                // Mixed HEX+TET and homogeneous QUAD/TET keep a level-1 SS coarse space;
                // ss*_prolongate(..., from_level=1, ...) is valid.
                assert(smesh::semistructured_level(*from_space->mesh()) >= 1);
                assert(!ss_all_hex_family(*from_space->mesh()) || smesh::semistructured_level(*from_space->mesh()) > 1);

                SSTet4Transfer tets;
                for (size_t b = 0; b < to_space->mesh()->n_blocks() && !tets.fine_nxe; ++b) {
                    if (ss_block_family(*to_space->mesh(), b) == smesh::TET4) tets = tet_transfer(*from_space, *to_space);
                }
                return host_prolongation(from_space, to_space, [=](const real_t *const from, real_t *const to) {
                                    auto     &from_ssm   = *from_space->mesh();
                                    auto     &to_ssm     = *to_space->mesh();
                                    const int from_level = smesh::semistructured_level(from_ssm);
                                    const int to_level   = smesh::semistructured_level(to_ssm);
                                    for (size_t b = 0; b < from_ssm.n_blocks(); ++b) {
                                        auto            from_b  = from_ssm.block(b);
                                        auto            to_b    = to_ssm.block(b);
                                        const ptrdiff_t ne_from = transfer_nelements(from_space->mesh(), from_b);
                                        const ptrdiff_t ne_to   = transfer_nelements(to_space->mesh(), to_b);
                                        const ptrdiff_t ne      = ne_from < ne_to ? ne_from : ne_to;
                                        if (ne == 0) {
                                            continue;
                                        }
                                        const auto fam = ss_block_family(from_ssm, b);
                                        if (fam == smesh::HEX8) {
                                            smesh::sshex8_prolongate_team(ne,
                                                                     from_level,
                                                                     1,
                                                                     from_b->elements()->data(),
                                                                     to_level,
                                                                     1,
                                                                     to_b->elements()->data(),
                                                                     from_space->block_size(),
                                                                     from,
                                                                     to);
                                        } else if (fam == smesh::QUAD4) {
                                            smesh::ssquad4_prolongate_team(ne,
                                                                      from_level,
                                                                      1,
                                                                      from_b->elements()->data(),
                                                                      to_level,
                                                                      1,
                                                                      to_b->elements()->data(),
                                                                      from_space->block_size(),
                                                                      from,
                                                                      to);
                                        } else {
                                            sstet4_prolongate_team(tets,
                                                                   ne,
                                                                   from_b->elements()->data(),
                                                                   to_b->elements()->data(),
                                                                   from_space->block_size(),
                                                                   from,
                                                                   to);
                                        }
                                    }
                                });
            }

            return host_prolongation(from_space, to_space, [=](const real_t *const from, real_t *const to) {
                                smesh::hierarchical_prolongation_team(
                                        from_space->element_type(),
                                        to_space->element_type(),
                                        transfer_nelements(to_space->mesh(), to_space->mesh()->block(0)),
                                        to_space->mesh()->elements(0)->data(),
                                        from_space->block_size(),
                                        from,
                                        to);
                            });
        }
    }

    std::shared_ptr<Operator<real_t>> make_op(const std::shared_ptr<smesh::AbstractRestrict<real_t>> &op) {
        return make_op<real_t>(
                op->rows(),
                op->cols(),
                [=](const real_t *const from, real_t *const to) { op->apply(from, to); },
                op->execution_space());
    }

    std::shared_ptr<Operator<real_t>> create_hierarchical_restriction(const std::shared_ptr<FunctionSpace> &from_space,
                                                                      const std::shared_ptr<FunctionSpace> &to_space,
                                                                      const ExecutionSpace                  es) {
#ifdef SFEM_ENABLE_CUDA
        if (es == EXECUTION_SPACE_DEVICE && from_space->has_semi_structured_mesh() &&
            ss_all_of_family(*from_space->mesh(), smesh::TET4)) {
            assert_supported_ss_transfer_meshes(*to_space->mesh(), *from_space->mesh());
            const ExecutionContext context(es);
            auto                   transfer = std::make_shared<DeviceTetTransfer>(to_space, from_space, context.stream());
            transfer->count_incidence();
            return make_op<real_t>(
                    from_space->n_dofs(),
                    to_space->n_dofs(),
                    [transfer](const real_t *const from, real_t *const to) { transfer->restrict_to_coarse(from, to); },
                    context);
        }
#endif
        if (es == EXECUTION_SPACE_HOST && from_space->has_semi_structured_mesh() && ss_all_of_family(*from_space->mesh(), smesh::TET4)) {
            return host_tet_restriction(from_space, to_space);
        }

        auto op = smesh::Restrict<real_t>::create(from_space->mesh(), to_space->mesh(), es, from_space->block_size());
        if (es == EXECUTION_SPACE_HOST) {
            // Its kernels shared by the region's threads, its exchanges the master thread's.
            return make_team_lambda_op<real_t>(from_space->n_dofs(),
                                               to_space->n_dofs(),
                                               mesh_is_mpi(to_space->mesh()),
                                               [op](const Team &, const real_t *const from, real_t *const to) { op->team_apply(from, to); });
        }
        return make_op<real_t>(
                from_space->n_dofs(),
                to_space->n_dofs(),
                [=](const real_t *const from, real_t *const to) { op->apply(from, to); },
                op->execution_space());
    }

    std::shared_ptr<Operator<real_t>> create_constrained_transfer(const std::shared_ptr<Operator<real_t>> &transfer,
                                                                  const std::shared_ptr<Function>         &f,
                                                                  const std::ptrdiff_t                     cols,
                                                                  const ExecutionSpace                     es) {
        const std::ptrdiff_t rows          = f->space()->n_dofs();
        auto                 team_transfer = std::dynamic_pointer_cast<TeamOperator<real_t>>(transfer);
        if (es == EXECUTION_SPACE_HOST && team_transfer && f->team_constraints_supported()) {
            return make_team_lambda_op<real_t>(
                    rows,
                    cols,
                    mesh_is_mpi(f->space()->mesh()),
                    [team_transfer, f](const Team &team, const real_t *const from, real_t *const to) {
                        team_transfer->team_apply(team, from, to);
                        f->team_apply_zero_constraints(team, to);
                    },
                    [team_transfer, f]() {
                        // Both, whatever the other gave (a prepare may gather over the ranks).
                        const bool transfer_ok    = team_transfer->prepare() == SFEM_SUCCESS;
                        const bool constraints_ok = f->team_prepare_constraints() == SFEM_SUCCESS;
                        return transfer_ok && constraints_ok ? SFEM_SUCCESS : SFEM_FAILURE;
                    });
        }

        return sfem::make_op<real_t>(
                rows,
                cols,
                [transfer, f](const real_t *const from, real_t *const to) {
                    transfer->apply(from, to);
                    f->apply_zero_constraints(to);
                },
                es);
    }

}  // namespace sfem
