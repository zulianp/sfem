#include "sfem_ALSelfContactSolver.hpp"

#include "sfem_BSR.hpp"
#include "sfem_BSRTangent.hpp"
#include "sfem_Checkpoint.hpp"
#include "sfem_Function.hpp"
#include "sfem_FunctionSpace.hpp"
#include "sfem_QuantBSRStore.hpp"
#include "sfem_MixedPrecisionShiftableBlockSymJacobi.hpp"
#include "sfem_ShiftableJacobi.hpp"
#include "sfem_TeamOperator.hpp"
#include "sfem_TeamReduction.hpp"
#include "sfem_TimeScheme.hpp"
#include "sfem_ALPairOps.hpp"
#include "sfem_cg.hpp"
#include "sfem_mask.hpp"

#include "ops/generated/owner_computes.hpp"
#include "smesh_env.hpp"
#include "smesh_graph.hpp"
#include "smesh_mesh.hpp"

#include "integrations/smesh/sccd_smesh_ccd.hpp"

#ifdef SFEM_ENABLE_CHOLMOD
#include "sfem_CholmodSolver.hpp"
#endif

#ifdef SFEM_ENABLE_CUDA
#include "cuda/sfem_ALPairOps_cuda.hpp"
#include "sfem_BSR_cuda.hpp"
#include "sfem_cuda_QuantBSRStore.hpp"
#endif

#include "sfem_blas_factory.hpp"
#include "smesh_device_buffer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <type_traits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace sfem {

    namespace {

        real_t al_max_abs(const ptrdiff_t n, const real_t* const SFEM_RESTRICT x) {
            real_t m = 0;
            for (ptrdiff_t i = 0; i < n; ++i) m = std::max(m, std::abs(x[i]));
            return m;
        }

        real_t al_dot(const ptrdiff_t n, const real_t* const SFEM_RESTRICT a, const real_t* const SFEM_RESTRICT b) {
            real_t s = 0;
            for (ptrdiff_t i = 0; i < n; ++i) s += a[i] * b[i];
            return s;
        }

        const int SYM[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};

    }  // namespace

    class ALSelfContactSolver::Impl {
    public:
        std::shared_ptr<Function> f;
        ALSelfContactOptions      opts;

        // Where the step runs: the function's execution space. On the device every per-step buffer, the pairs
        // and the pair loops are there (sfem_ALPairOps_cuda.hpp), the linear solve CG on the function's BSR
        // tangent and the pairs' operator; the host keeps copies of the geometry for the intersection test.
        ExecutionSpace                es{EXECUTION_SPACE_HOST};
        bool                          dev{false};
        void*                         stream{nullptr};
        std::shared_ptr<BLAS<real_t>> blas;
        ptrdiff_t                 nn{0};  // nodes
        ptrdiff_t                 ne{0};  // elements
        smesh::ElemType           element_type{smesh::TET4};  // TET4 or HEX8
        SharedBuffer<idx_t*>      elements;
        SharedBuffer<real_t>      X;     // reference positions, AoS
        SharedBuffer<real_t>      Dinv;  // TET4: 9 per element, the inverse reference edge matrices
        SharedBuffer<char>        fixed;  // per dof: prescribed (the function's constraints)
        std::shared_ptr<TimeScheme> scheme;

        // Surface and CCD
        std::shared_ptr<Mesh>              surface;
        SharedBuffer<idx_t>                surface_to_body;
        SharedBuffer<idx_t*>               faces;  // 3 (triangles) or 4 (quads, wound around) x n_faces (surface vertices)
        SharedBuffer<idx_t*>               edges;  // 2 x n_edges (surface vertices)
        ALSurfaceView                      sv;
        std::shared_ptr<sccd::CCD<real_t>> ccd;
        SharedBuffer<real_t*>              p0, p1;
        SharedBuffer<real_t>               vertex_toi;

        real_t h{0};           // median surface edge length (reference)
        real_t newton_cap{0};  // largest exact-tangent Newton step (max norm)
        real_t tol_len{0};

        // The committed state (the step's start) and the working pairs
        SharedBuffer<real_t>     u_n;
        std::shared_ptr<ALPairs> committed;
        std::shared_ptr<ALPairs> pairs;
        ALSelfContactStats       stats;

        // The linear system on the node graph of the elements and the pairs, 3 x 3 blocks, the prescribed dofs'
        // rows and columns the identity
        bool                  use_cg{false};
        bool                  f32{false};
        int                   qbits{0};
        bool                  fused{false};
        SharedBuffer<count_t> node_rowptr;
        SharedBuffer<idx_t>   node_colidx;
        SharedBuffer<real_t>  values;    // f64 BSR
        SharedBuffer<float>   values32;  // f32 BSR (instead of values)

        // The elements' node graph (the function space's) and, per linearisation, the pairs' node slots by node:
        // node pc_nodes[k] is in slots pc_slot[pc_ptr[k] .. pc_ptr[k + 1]] (slot = nodes_per_pair pair + index,
        // increasing), node_pc[a] = k (-1: in no pair); the union graph's rows of the nodes in pairs (merged)
        std::shared_ptr<CRSGraph>            elem_graph;
        std::vector<std::pair<idx_t, idx_t>> pc_entries;
        std::vector<idx_t>                   pc_nodes;
        std::vector<count_t>                 pc_ptr;
        std::vector<idx_t>                   pc_slot;
        std::vector<idx_t>                   node_pc;
        std::vector<idx_t>                   merged;
        std::vector<count_t>                 merged_ptr;
        std::vector<count_t>                 merged_len;
        std::vector<count_t>                 next_rowptr;

#ifdef SFEM_ENABLE_CHOLMOD
        std::shared_ptr<CholmodSolver> cholmod;
        SharedBuffer<count_t>          chol_rowptr;  // the scalar expansion of the node graph
        SharedBuffer<idx_t>            chol_colidx;
#endif

        // Quantized BSR: the material's tangent alone on the elements' node graph, the inertia and the prescribed
        // dofs' identity in its diagonal pass; the contact applied beside it in double (pc_u: 3 per pair)
        std::shared_ptr<inexact::BsrStore> qstore;
        SharedBuffer<real_t>               qdiag;
        const ALLinearised*                qlin{nullptr};
        const ALLinearised*                pc_of{nullptr};  // the linearisation pc_* are of
        std::vector<real_t>                pc_u;

        // Fused CG
        SharedBuffer<real_t> jinv;
        SharedBuffer<real_t> f_r, f_z, f_p, f_Ap;
        std::vector<real_t>  f_sums;
        std::vector<real_t>  f_parts;

        std::shared_ptr<Operator<real_t>>                A;
        std::shared_ptr<ConjugateGradient<real_t>>       cg;
        std::shared_ptr<ShiftableBlockSymJacobi<real_t>> jacobi;
        // On the device: the inverse blocks in single precision, which CG's fused update reads every iteration
        // (3 % an iteration at n = 200, no change in iterations); SFEM_AL_JACOBI_F32=0 keeps them in real_t
        std::shared_ptr<MixedPrecisionShiftableBlockSymJacobi<real_t, float>> jacobi32;
        SharedBuffer<real_t>                             block_diag;  // 6 per node
        SharedBuffer<mask_t>                             no_mask;
        long                                             linear_its{0};

        // The device path: the function's tangent, the pairs' products (3 per pair), the constrained dofs (1 on
        // them), the node slots and the bookkeeping's scratch; the host's copies of the geometry
        std::shared_ptr<BSRTangent>       tangent;
        SharedBuffer<real_t>              constrained;
        SharedBuffer<real_t>              xh_last;  // mu_balance's last xh
        SharedBuffer<idx_t*>              elements_host;
        SharedBuffer<real_t>              X_host, Dinv_host;
        SharedBuffer<idx_t*>              edges_host;
        SharedBuffer<idx_t>               to_body_dev;
        SharedBuffer<idx_t*>              faces_dev;
        ALSurfaceView                     sv_host;
        // The pairs a checkpoint was given (write_state): the host's copy of the device's, alive until the
        // next, as Checkpoint reads host bytes when it writes the file (asynchronously)
        std::shared_ptr<ALPairs> checkpoint_pairs;
#ifdef SFEM_ENABLE_CUDA
        std::unique_ptr<ALDeviceScratch> dscratch;
        ALDeviceSlots                    dslots;
        SharedBuffer<idx_t>              fixed_dofs;  // the fixed dofs listed, for the product's identity rows
        ptrdiff_t                        n_fixed_dofs{0};
#endif

        // Work vectors (3 x nn unless stated)
        SharedBuffer<real_t> M3;  // 9 per pair
        SharedBuffer<real_t> F;   // 3 per pair: the pairs' forces
        SharedBuffer<real_t> g, p, rhs, xtrial, xh, xa, d, d_prev, Ap, pos;
        SharedBuffer<int>    active;

        ptrdiff_t n_dofs() const { return 3 * nn; }

        // ------------------------------------------------------------------------------------ vectors (in es)

        real_t dot(const real_t* const a, const real_t* const b) const { return dev ? blas->dot(n_dofs(), a, b) : al_dot(n_dofs(), a, b); }

        real_t max_abs(const real_t* const x) const {
#ifdef SFEM_ENABLE_CUDA
            if (dev) return d_al_max_abs(n_dofs(), x, stream);
#endif
            return al_max_abs(n_dofs(), x);
        }

        void copy(const real_t* const src, real_t* const dst) const {
            if (dev) {
                blas->copy(n_dofs(), src, dst);
            } else {
                std::memcpy(dst, src, n_dofs() * sizeof(real_t));
            }
        }

        /// out = y + r p
        void axpy_into(const real_t* const y, const real_t r, const real_t* const pp, real_t* const out) const {
            if (dev) {
                blas->zaxpby(n_dofs(), 1, y, r, pp, out);
                return;
            }
            const ptrdiff_t n = n_dofs();
            for (ptrdiff_t i = 0; i < n; ++i) out[i] = y[i] + r * pp[i];
        }

        /// y += r p
        void axpy(const real_t r, const real_t* const pp, real_t* const y) const {
            if (dev) {
                blas->axpy(n_dofs(), r, pp, y);
                return;
            }
            const ptrdiff_t n = n_dofs();
            for (ptrdiff_t i = 0; i < n; ++i) y[i] += r * pp[i];
        }

        /// out = x + w (xh - x)
        void blend(const real_t* const x, const real_t w, const real_t* const xh, real_t* const out) const {
            if (dev) {
                blas->zaxpby(n_dofs(), 1 - w, x, w, xh, out);
                return;
            }
            const ptrdiff_t n = n_dofs();
            for (ptrdiff_t i = 0; i < n; ++i) out[i] = x[i] + w * (xh[i] - x[i]);
        }

        /// max over the nodes of |z - x0|
        real_t distance(const real_t* const SFEM_RESTRICT z, const real_t* const SFEM_RESTRICT x0) const {
#ifdef SFEM_ENABLE_CUDA
            if (dev) return d_al_max_distance(nn, z, x0, stream);
#endif
            real_t m = 0;
            for (ptrdiff_t v = 0; v < nn; ++v) {
                const real_t a = z[3 * v] - x0[3 * v], b = z[3 * v + 1] - x0[3 * v + 1], c = z[3 * v + 2] - x0[3 * v + 2];
                m              = std::max(m, a * a + b * b + c * c);
            }
            return std::sqrt(m);
        }

        template <typename T>
        SharedBuffer<T> buffer(const ptrdiff_t n) const {
            return create_buffer<T>(std::max<ptrdiff_t>(n, 1), es);
        }

        /// The contact terms of the Lagrangian at y (al_energy)
        real_t contact_energy(const ALLinearised& lin, const real_t mu, const real_t* const x, const real_t* const y) const {
#ifdef SFEM_ENABLE_CUDA
            if (dev) return d_al_energy(al_view(lin), mu, opts.friction, x, u_n->data(), y, stream);
#endif
            return al_energy(lin, mu, opts.friction, x, u_n->data(), y);
        }

        // ------------------------------------------------------------------------------------ body

        /// The function's energy at y, +inf where it is not finite (an inverted element)
        real_t bulk_value(const real_t* const SFEM_RESTRICT y) const {
            real_t v = 0;
            if (f->energy_merit(y, &v) != SFEM_SUCCESS || !std::isfinite(v)) return INFINITY;
            return v;
        }

        /// The smallest det F at the displacement u (in es)
        real_t min_det_jacobian(const real_t* const SFEM_RESTRICT u, ptrdiff_t* const n_inverted = nullptr) const {
#ifdef SFEM_ENABLE_CUDA
            if (dev) {
                if (element_type == smesh::HEX8) return d_al_min_det_jacobian_hex8(ne, elements->data(), X->data(), u, n_inverted, stream);
                return d_al_min_det_jacobian_tet4(ne, elements->data(), Dinv->data(), X->data(), u, n_inverted, stream);
            }
#endif
            return min_det_jacobian_host(u, n_inverted);
        }

        /// The same of a host displacement u
        real_t min_det_jacobian_host(const real_t* const SFEM_RESTRICT u, ptrdiff_t* const n_inverted = nullptr) const {
            if (element_type == smesh::HEX8) return al_min_det_jacobian_hex8(ne, elements_host->data(), X_host->data(), u, n_inverted);
            return al_min_det_jacobian_tet4(ne, elements_host->data(), Dinv_host->data(), X_host->data(), u, n_inverted);
        }

        // ------------------------------------------------------------------------------------ pairs

        ALLinearised linearise(const real_t* const x) const {
            SFEM_TRACE_SCOPE("ALSelfContactSolver::linearise");
            auto lin = ALLinearised::create(pairs->size, sv.nodes_per_pair(), es);
#ifdef SFEM_ENABLE_CUDA
            if (dev) {
                d_al_linearise(al_view(*pairs), sv, X->data(), x, opts.delta, al_view(lin), stream);
                return lin;
            }
#endif
            al_linearise(*pairs, sv, X->data(), x, opts.delta, lin);
            return lin;
        }

        /// Pairs colliding on the straight motion x0 -> x1 (displacements; toi < 1), from sccd; vertex-face pairs
        /// with the vertex on the face and edge-edge pairs sharing a vertex are skipped.
        ptrdiff_t impacts(const real_t* const SFEM_RESTRICT x0,
                          const real_t* const SFEM_RESTRICT x1,
                          SharedBuffer<int>&                kind,
                          SharedBuffer<idx_t>&              first,
                          SharedBuffer<idx_t>&              second,
                          SharedBuffer<real_t>&             toi) {
            SFEM_TRACE_SCOPE("ALSelfContactSolver::impacts");

            const ptrdiff_t ns = surface->n_nodes();
#ifdef SFEM_ENABLE_CUDA
            if (dev) {
                d_al_surface_positions(ns, to_body_dev->data(), X->data(), x0, x1, p0->data(), p1->data(), stream);
                d_al_synchronize(stream);  // sccd's queries run on its own stream
            } else
#endif
            {
                const idx_t* const  map = surface_to_body->data();
                const real_t* const XX  = X->data();
                real_t** const      q0  = p0->data();
                real_t** const      q1  = p1->data();
#pragma omp parallel for
                for (ptrdiff_t i = 0; i < ns; ++i) {
                    for (int dd = 0; dd < 3; ++dd) {
                        q0[dd][i] = XX[3 * map[i] + dd] + x0[3 * map[i] + dd];
                        q1[dd][i] = XX[3 * map[i] + dd] + x1[3 * map[i] + dd];
                    }
                }
            }

            SharedBuffer<idx_t>  v_overlap, f_overlap, e0_overlap, e1_overlap;
            SharedBuffer<real_t> vf_tois, ee_tois;
            ccd->find_impact_times(p0, p1, v_overlap, f_overlap, vf_tois, e0_overlap, e1_overlap, ee_tois, opts.ccd_max_depth, opts.ccd_tol);

            const ptrdiff_t n_vf = v_overlap ? (ptrdiff_t)v_overlap->size() : 0;
            const ptrdiff_t n_ee = e0_overlap ? (ptrdiff_t)e0_overlap->size() : 0;

            // Quad skins: the contacts inside curved faces, typed (vertex-face and edge-edge ones it also sees
            // come out with the keys of those queries, and merge with them)
            ALTypedImpacts       typed;
            SharedBuffer<int8_t> ff_kind;
            SharedBuffer<idx_t>  ff_first, ff_second;
            SharedBuffer<real_t> ff_tois;
            if (face_face()) {
                ccd->find_face_face_impacts(p0, p1, ff_kind, ff_first, ff_second, ff_tois, opts.ccd_max_depth, opts.ccd_tol, opts.ccd_witness * opts.delta);
                typed.n = ff_kind ? (ptrdiff_t)ff_kind->size() : 0;
                if (typed.n) {
                    typed.kind   = ff_kind->data();
                    typed.first  = ff_first->data();
                    typed.second = ff_second->data();
                    typed.toi    = ff_tois->data();
                }
            }
            const ptrdiff_t cap = std::max<ptrdiff_t>(n_vf + n_ee + typed.n, 1);

            kind   = buffer<int>(cap);
            first  = buffer<idx_t>(cap);
            second = buffer<idx_t>(cap);
            toi    = buffer<real_t>(cap);
#ifdef SFEM_ENABLE_CUDA
            if (dev) {
                return d_al_filter_impacts(sv,
                                           n_vf,
                                           n_vf ? v_overlap->data() : nullptr,
                                           n_vf ? f_overlap->data() : nullptr,
                                           n_vf ? vf_tois->data() : nullptr,
                                           n_ee,
                                           n_ee ? e0_overlap->data() : nullptr,
                                           n_ee ? e1_overlap->data() : nullptr,
                                           n_ee ? ee_tois->data() : nullptr,
                                           kind->data(),
                                           first->data(),
                                           second->data(),
                                           toi->data(),
                                           *dscratch,
                                           stream,
                                           typed);
            }
#endif
            return al_filter_impacts(sv,
                                     n_vf,
                                     n_vf ? v_overlap->data() : nullptr,
                                     n_vf ? f_overlap->data() : nullptr,
                                     n_vf ? vf_tois->data() : nullptr,
                                     n_ee,
                                     n_ee ? e0_overlap->data() : nullptr,
                                     n_ee ? e1_overlap->data() : nullptr,
                                     n_ee ? ee_tois->data() : nullptr,
                                     kind->data(),
                                     first->data(),
                                     second->data(),
                                     toi->data(),
                                     typed);
        }

        /// Whether the CCD runs the face-face query (quad skins, ccd_face_face)
        bool face_face() const { return sv.face_nodes == 4 && opts.ccd_face_face; }

        /// Algorithm 3 of the paper: of the new colliding pairs, those that are the earliest impact of one of
        /// their vertices (each vertex's time capped at vertex_cap) join the active set (all_impacts: all of
        /// them); then pairs with weight below 0.01 leave it. Returns the added.
        int update_active_set(const ptrdiff_t             n,
                              const SharedBuffer<int>&    kind,
                              const SharedBuffer<idx_t>&  first,
                              const SharedBuffer<idx_t>&  second,
                              const SharedBuffer<real_t>& toi,
                              const real_t                vertex_cap) {
            SFEM_TRACE_SCOPE("ALSelfContactSolver::update_active_set");
            ptrdiff_t added = 0;
#ifdef SFEM_ENABLE_CUDA
            if (dev) {
                pairs = d_al_merge_active_set(*pairs,
                                              sv,
                                              n,
                                              kind->data(),
                                              first->data(),
                                              second->data(),
                                              toi->data(),
                                              vertex_cap,
                                              opts.all_impacts,
                                              surface->n_nodes(),
                                              vertex_toi->data(),
                                              &added,
                                              *dscratch,
                                              stream);
                return (int)added;
            }
#endif
            pairs = al_merge_active_set(*pairs,
                                        sv,
                                        n,
                                        kind->data(),
                                        first->data(),
                                        second->data(),
                                        toi->data(),
                                        vertex_cap,
                                        opts.all_impacts,
                                        surface->n_nodes(),
                                        vertex_toi->data(),
                                        &added);
            return (int)added;
        }

        // ------------------------------------------------------------------------------------ linear system

        /// The elements' node graph: the function space's (shared, it holds every diagonal entry)
        void element_graph() {
            if (elem_graph) return;
            elem_graph               = f->space()->node_to_node_graph();
            const count_t* const erp = elem_graph->rowptr()->data();
            const idx_t* const   eci = elem_graph->colidx()->data();
            for (ptrdiff_t a = 0; a < nn; ++a) {
                if (!std::binary_search(eci + erp[a], eci + erp[a + 1], (idx_t)a)) {
                    SFEM_ERROR("ALSelfContactSolver: the node graph has no diagonal entry at node %ld\n", (long)a);
                }
            }
            node_pc.assign(nn, -1);
        }

        /// The pairs' node slots by node (pc_*, node_pc) of the linearisation lin. A slot that repeats its pair's
        /// first node (an edge-edge pair's fifth on a quad skin, weight 0) is left out.
        void pair_slots(const ALLinearised& lin) {
            for (const idx_t a : pc_nodes) node_pc[a] = -1;
            al_pair_slots(lin, pc_entries, pc_nodes, pc_ptr, pc_slot);
            for (size_t k = 0; k < pc_nodes.size(); ++k) node_pc[pc_nodes[k]] = (idx_t)k;
            pc_u.resize(3 * std::max<ptrdiff_t>(lin.size, 1));

            ptrdiff_t maxdeg = 0, at = -1;
            for (size_t k = 0; k < pc_nodes.size(); ++k) {
                if (pc_ptr[k + 1] - pc_ptr[k] > maxdeg) {
                    maxdeg = pc_ptr[k + 1] - pc_ptr[k];
                    at     = pc_nodes[k];
                }
            }
            if (maxdeg > 1024) fprintf(stderr, "ALSelfContactSolver: node %ld in %ld pairs (%ld pairs)\n", (long)at, (long)maxdeg, (long)lin.size);
            pc_of = &lin;
        }

        /// The node slots of lin (pair_slots, built with its pattern)
        ALSlotsView slots(const ALLinearised& lin) const {
            if (pc_of != &lin) SFEM_ERROR("ALSelfContactSolver: the pair slots are not those of this linearisation\n");
#ifdef SFEM_ENABLE_CUDA
            if (dev) return dslots.view();
#endif
            ALSlotsView v;
            v.rows  = (ptrdiff_t)pc_nodes.size();
            v.nodes = pc_nodes.data();
            v.ptr   = pc_ptr.data();
            v.slot  = pc_slot.data();
            return v;
        }

        /// The system's pattern for lin: the elements' node graph and the pairs' couplings (their nodes' slots,
        /// pair_slots, per linearisation). The union graph and the operators are rebuilt only if it changed.
        void build_pattern(const ALLinearised& lin) {
            SFEM_TRACE_SCOPE("ALSelfContactSolver::build_pattern");
#ifdef SFEM_ENABLE_CUDA
            if (dev) {
                device_pattern(lin);
                return;
            }
#endif
            element_graph();
            pair_slots(lin);

            if (qbits) {
                quantized_pattern();
                return;
            }

            // The union's rows of the nodes in pairs: the element row and the pairs' nodes, sorted, unique
            const ptrdiff_t           n   = nn;
            const int                 npp = lin.nodes_per_pair;
            const idx_t* const* const ln  = lin.nodes->data();
            const count_t* const      erp = elem_graph->rowptr()->data();
            const idx_t* const        eci = elem_graph->colidx()->data();
            const ptrdiff_t           npc = (ptrdiff_t)pc_nodes.size();
            merged_ptr.resize(npc + 1);
            merged_len.resize(npc);
            merged_ptr[0] = 0;
            for (ptrdiff_t k = 0; k < npc; ++k) {
                const idx_t a     = pc_nodes[k];
                merged_ptr[k + 1] = merged_ptr[k] + (erp[a + 1] - erp[a]) + npp * (pc_ptr[k + 1] - pc_ptr[k]);
            }
            merged.resize(std::max<count_t>(merged_ptr[npc], 1));
#pragma omp parallel for schedule(dynamic, 64)
            for (ptrdiff_t k = 0; k < npc; ++k) {
                const idx_t a   = pc_nodes[k];
                idx_t* const row = &merged[merged_ptr[k]];
                ptrdiff_t    len = erp[a + 1] - erp[a];
                std::copy(eci + erp[a], eci + erp[a + 1], row);
                for (count_t e = pc_ptr[k]; e < pc_ptr[k + 1]; ++e) {
                    const ptrdiff_t q = pc_slot[e] / npp;
                    for (int b = 0; b < npp; ++b) row[len++] = ln[b][q];
                }
                std::sort(row, row + len);
                merged_len[k] = (count_t)(std::unique(row, row + len) - row);
            }

            next_rowptr.resize(n + 1);
            next_rowptr[0] = 0;
            for (ptrdiff_t a = 0; a < n; ++a) {
                const idx_t k      = node_pc[a];
                next_rowptr[a + 1] = next_rowptr[a] + (k < 0 ? erp[a + 1] - erp[a] : merged_len[k]);
            }
            const auto row_of = [&](const ptrdiff_t a) -> const idx_t* {
                const idx_t k = node_pc[a];
                return k < 0 ? eci + erp[a] : &merged[merged_ptr[k]];
            };

            bool same = node_rowptr && std::equal(next_rowptr.begin(), next_rowptr.end(), node_rowptr->data());
            if (same) {
                const idx_t* const old = node_colidx->data();
                int                differ = 0;
#pragma omp parallel for reduction(| : differ)
                for (ptrdiff_t a = 0; a < n; ++a) {
                    const count_t b = next_rowptr[a], len = next_rowptr[a + 1] - b;
                    differ |= std::memcmp(old + b, row_of(a), len * sizeof(idx_t)) != 0;
                }
                same = !differ;
            }
            if (same) return;

            const count_t nnz = next_rowptr[n];
            node_rowptr       = create_host_buffer<count_t>(n + 1);
            node_colidx       = create_host_buffer<idx_t>(std::max<count_t>(nnz, 1));
            std::copy(next_rowptr.begin(), next_rowptr.end(), node_rowptr->data());
            {
                idx_t* const ci = node_colidx->data();
#pragma omp parallel for
                for (ptrdiff_t a = 0; a < n; ++a) {
                    const idx_t* const r = row_of(a);
                    std::copy(r, r + (next_rowptr[a + 1] - next_rowptr[a]), ci + next_rowptr[a]);
                }
            }
            const count_t* const nrp = node_rowptr->data();
            const idx_t* const   nci = node_colidx->data();

            auto rp = node_rowptr;
            auto ci = node_colidx;
            if (f32) {
                values32 = create_host_buffer<float>(9 * std::max<count_t>(nnz, 1));
                auto v32 = values32;
                A = make_team_lambda_op<real_t>(3 * n, 3 * n, false, [rp, ci, v32](const Team& team, const real_t* const x, real_t* const y) {
                    const count_t* const r = rp->data();
                    bsr_spmv_rows<count_t, idx_t, float, real_t>(team.begin / 3, team.end / 3, 3, 3, r, r + 1, ci->data(), v32->data(), real_t(1), x, y);
                });
            } else {
                values  = create_host_buffer<real_t>(9 * std::max<count_t>(nnz, 1));
                auto va = values;
                A = make_team_lambda_op<real_t>(3 * n, 3 * n, false, [rp, ci, va](const Team& team, const real_t* const x, real_t* const y) {
                    const count_t* const r = rp->data();
                    bsr_spmv_rows(team.begin / 3, team.end / 3, 3, 3, r, r + 1, ci->data(), va->data(), real_t(1), x, y);
                });
            }

#ifdef SFEM_ENABLE_CHOLMOD
            if (cholmod) {
                chol_rowptr = create_host_buffer<count_t>(3 * n + 1);
                chol_colidx = create_host_buffer<idx_t>(9 * std::max<count_t>(nnz, 1));
                smesh::crs_graph_block_to_scalar<idx_t, count_t>(n, 3, nrp, nci, chol_rowptr->data(), chol_colidx->data());
                cholmod->analyse(3 * n, chol_rowptr, chol_colidx);
            }
#else
            (void)nrp;
            (void)nci;
#endif

            if (use_cg) {
                if (cg) {
                    cg->set_op(A);
                } else {
                    create_cg();
                }
            }
        }

#ifdef SFEM_ENABLE_CUDA
        /// The device's system: the function's BSR tangent (its own graph, once) and the pairs' operator
        /// beside it, matrix-free on the node slots of lin
        void device_pattern(const ALLinearised& lin) {
            d_al_pair_slots(al_view(lin), nn, dslots, *dscratch, stream);
            pc_of = &lin;
            if (A) return;

            if (qbits) {
                // The quantized store on the device (the GPU materials' `bsr` store): the material's tangent
                // encoded in the node graph's order, the inertia its fused diagonal; the prescribed rows the
                // identity after the product, the pairs' operator beside it
                const auto enc  = qbits == 8 ? InexactOptions::Encoding::I8_BLOCK : qbits == 32 ? InexactOptions::Encoding::F32 : InexactOptions::Encoding::F16;
                auto       grph = f->space()->element_node_graph();
                qstore          = inexact::cuda::create_bsr_store(grph, enc, true, stream, grph->n_nodes() >= (ptrdiff_t(1) << 20));
                qdiag           = buffer<real_t>(3 * nn);
                qstore->set_diagonal(qdiag->data());
                A = make_op<real_t>(
                        n_dofs(),
                        n_dofs(),
                        [this](const real_t* const x, real_t* const y) {
                            qstore->apply(x, y);
                            pairs_and_fixed_rows(x, y);
                        },
                        ExecutionContext(es, stream));
                create_cg();
                return;
            }

            tangent = BSRTangent::create(f, ExecutionContext(es, stream), f32 ? 4 : (int)sizeof(real_t));
            if (!tangent) SFEM_ERROR("ALSelfContactSolver: no device BSR tangent of the function\n");
            const auto vt = tangent->values_type();
            if (vt != smesh::SMESH_FLOAT32 && vt != smesh::SMESH_FLOAT64) SFEM_ERROR("ALSelfContactSolver: device BSR tangent values neither f32 nor f64\n");
            // sfem's BSR kernel on the tangent's arrays, then the pairs and the identity rows in one launch (the
            // tangent's own op() copies the prescribed dofs in launches of its own)
            A = make_op<real_t>(
                    n_dofs(),
                    n_dofs(),
                    [this, vt](const real_t* const x, real_t* const y) {
                        const ptrdiff_t rows = tangent->block_rows();
                        if (vt == smesh::SMESH_FLOAT32) {
                            d_bsr_spmv_native<count_t, idx_t, float, real_t>(
                                    rows, 3, tangent->rowptr(), tangent->colidx(), (const float*)tangent->values(), real_t(1), x, y, stream);
                        } else {
                            d_bsr_spmv_native<count_t, idx_t, double, real_t>(
                                    rows, 3, tangent->rowptr(), tangent->colidx(), (const double*)tangent->values(), real_t(1), x, y, stream);
                        }
                        pairs_and_fixed_rows(x, y);
                    },
                    ExecutionContext(es, stream));
            create_cg();
        }

        /// y += C x (the pairs of qlin, if any) and y = x on the fixed dofs, one launch
        void pairs_and_fixed_rows(const real_t* const x, real_t* const y) {
            const ALLinView lv = (qlin && qlin->size) ? al_view(*qlin) : ALLinView{};
            d_al_pair_apply(lv, dslots.view(), M3 ? M3->data() : nullptr, fixed->data(), fixed_dofs ? fixed_dofs->data() : nullptr, n_fixed_dofs, x, y, stream);
        }
#endif

        /// The quantized path's store, once, on the elements' node graph
        void quantized_pattern() {
            if (qstore) return;
            const ptrdiff_t n = nn;
            node_rowptr       = elem_graph->rowptr();
            node_colidx       = elem_graph->colidx();

            const auto enc = qbits == 8 ? InexactOptions::Encoding::I8_BLOCK : qbits == 32 ? InexactOptions::Encoding::F32 : InexactOptions::Encoding::F16;
            qstore = inexact::create_bsr_store(elem_graph, enc, true, false);
            qdiag  = create_host_buffer<real_t>(3 * n);
            qstore->set_diagonal(qdiag->data());
            A = make_team_lambda_op<real_t>(3 * n, 3 * n, false, [this](const Team& team, const real_t* const x, real_t* const y) {
                qstore->team_apply(team, x, y);
                contact_team_apply(team, x, y);
            });
            if (cg) {
                cg->set_op(A);
            } else {
                create_cg();
            }
        }

        /// y += C x, C the pairs' Hessian (block (a, b) of pair p: w_a w_b M3_p, free dofs only), in two passes
        /// of the team: u_p = M3_p sum_b w_b x_b per pair, then y_i += sum w_a u_p over node i's slots. No
        /// atomics, a fixed order; ends on a barrier. With `dot`, the thread's share of x . C x added to *dot.
        void contact_team_apply(const Team& team, const real_t* const SFEM_RESTRICT x, real_t* const SFEM_RESTRICT y, real_t* const dot = nullptr) {
            if (!qlin || qlin->size == 0) return;
            AL_DISPATCH_NPP(qlin->nodes_per_pair, SFEM_ERROR("contact_team_apply: %d node slots\n", qlin->nodes_per_pair), contact_team_apply_n<NPP_>(team, x, y, dot));
        }

        template <int NPP>
        void contact_team_apply_n(const Team& team, const real_t* const SFEM_RESTRICT x, real_t* const SFEM_RESTRICT y, real_t* const dot) {
            const ptrdiff_t            np = qlin->size;
            const idx_t* const* const  ln = qlin->nodes->data();
            const real_t* const* const lw = qlin->w->data();
            const real_t* const        m3 = M3->data();
            const char* const          fx = fixed->data();
            real_t* const              u  = pc_u.data();

            ptrdiff_t first, last;
            team.share(np, 1, &first, &last);
            for (ptrdiff_t q = first; q < last; ++q) {
                real_t s[3] = {0, 0, 0};
                for (int b = 0; b < NPP; ++b) {
                    const idx_t j = ln[b][q];
                    for (int dd = 0; dd < 3; ++dd)
                        if (!fx[3 * j + dd]) s[dd] += lw[b][q] * x[3 * j + dd];
                }
                const real_t* const m = &m3[9 * q];
                for (int i = 0; i < 3; ++i) u[3 * q + i] = m[3 * i] * s[0] + m[3 * i + 1] * s[1] + m[3 * i + 2] * s[2];
                if (dot) *dot += s[0] * u[3 * q] + s[1] * u[3 * q + 1] + s[2] * u[3 * q + 2];
            }
            team.barrier();
            const ptrdiff_t nc = (ptrdiff_t)pc_nodes.size();
            team.share(nc, 1, &first, &last);
            for (ptrdiff_t k = first; k < last; ++k) {
                real_t acc[3] = {0, 0, 0};
                for (count_t q = pc_ptr[k]; q < pc_ptr[k + 1]; ++q) {
                    const idx_t  pp = pc_slot[q] / NPP, a = pc_slot[q] % NPP;
                    const real_t w  = lw[a][pp];
                    for (int dd = 0; dd < 3; ++dd) acc[dd] += w * u[3 * pp + dd];
                }
                const idx_t i = pc_nodes[k];
                for (int dd = 0; dd < 3; ++dd)
                    if (!fx[3 * i + dd]) y[3 * i + dd] += acc[dd];
            }
            team.barrier();
        }

        /// The system at y: the function's tangent (material and inertia), exact or projected, and the pairs'
        /// blocks; the prescribed dofs' rows and columns the identity. Owner computes for the pairs: each thread
        /// adds into its own rows, a fixed summation order. With `material_diagonal`, also the diagonal 3 x 3
        /// blocks of the function's tangent alone (6 per node), for the block Jacobi.
        void assemble(const real_t* const SFEM_RESTRICT y, const bool projected, const ALLinearised& lin, real_t* const SFEM_RESTRICT material_diagonal = nullptr) {
            SFEM_TRACE_SCOPE("ALSelfContactSolver::assemble");
            if (dev && qstore) {
                blas->zeros(3 * nn, qdiag->data());
                if (scheme->inertia_op()->hessian_diag(y, qdiag->data()) != SFEM_SUCCESS) SFEM_ERROR("ALSelfContactSolver: inertia diagonal failed\n");
                f->set_tangent_projection(projected);
                // The material's rows (the constraints make the prescribed rows the identity), then the prescribed
                // columns eliminated too: the store keeps one triangle and mirrors it, and sums each row as
                // assembled, so the rows and the columns must agree
                const int err = qstore->update([&](const count_t* const rp, const idx_t* const ci, const smesh::PrimitiveType type, void* const v) {
                    if (type != smesh::SMESH_FLOAT32) return SFEM_FAILURE;
                    const InertiaLeftOut material_only;
                    if (f->hessian_bsr(y, rp, ci, type, v) != SFEM_SUCCESS) return SFEM_FAILURE;
#ifdef SFEM_ENABLE_CUDA
                    d_al_eliminate_fixed_bsr(nn, rp, ci, fixed->data(), (float*)v, stream);
#endif
                    return SFEM_SUCCESS;
                });
                f->set_tangent_projection(false);
                if (err != SFEM_SUCCESS) SFEM_ERROR("ALSelfContactSolver: quantized BSR update failed\n");
                qlin = &lin;
                (void)material_diagonal;
                return;
            }
            if (dev) {
                f->set_tangent_projection(projected);
                const int err = tangent->assemble(y);
                f->set_tangent_projection(false);
                if (err != SFEM_SUCCESS) SFEM_ERROR("ALSelfContactSolver: tangent assembly failed\n");
                qlin = &lin;
                (void)material_diagonal;
                return;
            }
            if (qstore) {
                const char* const fx = fixed->data();
                real_t* const     qd = qdiag->data();
                // The inertia's diagonal (alpha m per dof), the identity on the prescribed dofs
                std::fill(qd, qd + 3 * nn, real_t(0));
                if (scheme->inertia_op()->hessian_diag(y, qd) != SFEM_SUCCESS) SFEM_ERROR("ALSelfContactSolver: inertia diagonal failed\n");
#pragma omp parallel for
                for (ptrdiff_t i = 0; i < 3 * nn; ++i)
                    if (fx[i]) qd[i] = 1;
                qlin          = &lin;
                const int err = qstore->update([&](const count_t* const rp, const idx_t* const ci, const smesh::PrimitiveType type, void* const v) {
                    if (type != smesh::SMESH_FLOAT32 || rp[nn] != node_rowptr->data()[nn] || ci != node_colidx->data()) return SFEM_FAILURE;
                    InertiaLeftOut no_inertia;
                    assemble_into((float*)v, y, projected, lin, material_diagonal, false);
                    return SFEM_SUCCESS;
                });
                if (err != SFEM_SUCCESS) SFEM_ERROR("ALSelfContactSolver: quantized BSR update failed\n");
                if (material_diagonal) {  // the inertia, left out of the store's blocks
#pragma omp parallel for
                    for (ptrdiff_t a = 0; a < nn; ++a) {
                        material_diagonal[6 * a] += qd[3 * a];
                        material_diagonal[6 * a + 3] += qd[3 * a + 1];
                        material_diagonal[6 * a + 5] += qd[3 * a + 2];
                    }
                }
            } else if (f32) {
                assemble_into(values32->data(), y, projected, lin, material_diagonal, true);
            } else {
                assemble_into(values->data(), y, projected, lin, material_diagonal, true);
            }
        }

        template <typename T>
        void assemble_into(T* const SFEM_RESTRICT            val,
                           const real_t* const SFEM_RESTRICT y,
                           const bool                        projected,
                           const ALLinearised&               lin,
                           real_t* const SFEM_RESTRICT       material_diagonal,
                           const bool                        with_contact) {
            const ptrdiff_t      n    = nn;
            const char* const    fx   = fixed->data();
            const count_t* const nrp  = node_rowptr->data();
            const idx_t* const   nci  = node_colidx->data();
            const real_t* const  m3   = M3->data();
            const real_t* const* lw   = lin.w->data();
            const ptrdiff_t      nnzb = 9 * (ptrdiff_t)nrp[n];

            if (with_contact) {  // otherwise the quantized store's buffer, zeroed by the store
#pragma omp parallel for
                for (ptrdiff_t q = 0; q < nnzb; ++q) val[q] = 0;
            }
            f->set_tangent_projection(projected);
            int err;
            if constexpr (std::is_same_v<T, float>) {
                err = f->hessian_bsr(y, nrp, nci, smesh::SMESH_FLOAT32, val);
            } else {
                err = f->hessian_bsr(y, nrp, nci, val);
            }
            f->set_tangent_projection(false);
            if (err != SFEM_SUCCESS) SFEM_ERROR("ALSelfContactSolver: tangent assembly failed\n");

            if (material_diagonal) {
#pragma omp parallel for
                for (ptrdiff_t a = 0; a < n; ++a) {
                    const count_t q = (count_t)(std::lower_bound(nci + nrp[a], nci + nrp[a + 1], (idx_t)a) - nci);
                    for (int s = 0; s < 6; ++s) material_diagonal[6 * a + s] = (real_t)val[9 * q + 3 * SYM[s][0] + SYM[s][1]];
                }
            }

            // The prescribed dofs' rows and columns: the identity (in the quantized store's diagonal pass instead)
#pragma omp parallel for
            for (ptrdiff_t a = 0; a < n; ++a) {
                for (count_t q = nrp[a]; q < nrp[a + 1]; ++q) {
                    const idx_t b = nci[q];
                    for (int i = 0; i < 3; ++i) {
                        for (int k = 0; k < 3; ++k) {
                            if (!fx[3 * a + i] && !fx[3 * b + k]) continue;
                            val[9 * q + 3 * i + k] = (T)(with_contact && b == (idx_t)a && i == k ? 1 : 0);
                        }
                    }
                }
            }

            if (!with_contact) return;
            // The pairs' blocks, row by row over the nodes in pairs (each row one thread's, its pairs in their
            // order: the sums do not depend on the threads)
            const idx_t* const* const ln  = lin.nodes->data();
            const int                 npp = lin.nodes_per_pair;
            const ptrdiff_t           npc = (ptrdiff_t)pc_nodes.size();
#pragma omp parallel for schedule(dynamic, 64)
            for (ptrdiff_t k = 0; k < npc; ++k) {
                const idx_t        na   = pc_nodes[k];
                const idx_t* const cols = &nci[nrp[na]];
                const ptrdiff_t    len  = nrp[na + 1] - nrp[na];
                for (count_t e = pc_ptr[k]; e < pc_ptr[k + 1]; ++e) {
                    const ptrdiff_t pc = pc_slot[e] / npp;
                    const int       a  = pc_slot[e] % npp;
                    for (int b = 0; b < npp; ++b) {
                        const idx_t nb = ln[b][pc];
                        if (b > 0 && nb == ln[0][pc]) continue;  // an edge-edge pair's repeated slot (weight 0)
                        const ptrdiff_t col = std::lower_bound(cols, cols + len, nb) - cols;
                        const real_t    ww  = lw[a][pc] * lw[b][pc];
                        T* const        blk = &val[9 * (nrp[na] + col)];
                        for (int i = 0; i < 3; ++i) {
                            if (fx[3 * na + i]) continue;
                            for (int kk = 0; kk < 3; ++kk) {
                                if (fx[3 * nb + kk]) continue;
                                blk[3 * i + kk] += (T)(ww * m3[9 * pc + 3 * i + kk]);
                            }
                        }
                    }
                }
            }
        }

        /// Diagonal 3 x 3 blocks of the projected function tangent (positive definite whichever tangent the
        /// system uses) plus the contact's, the identity on the prescribed dofs, into sfem's block Jacobi.
        /// `y` null: the function's blocks are in block_diag already (assemble's material_diagonal, projected).
        void block_jacobi(const real_t* const SFEM_RESTRICT y, const ALLinearised& lin) {
            SFEM_TRACE_SCOPE("ALSelfContactSolver::block_jacobi");
#ifdef SFEM_ENABLE_CUDA
            if (dev) {
                real_t* const D = block_diagonal_buffer();
                blas->zeros(6 * nn, D);
                f->set_tangent_projection(true);
                const int err = f->hessian_block_diag_sym(y, D);
                f->set_tangent_projection(false);
                if (err != SFEM_SUCCESS) SFEM_ERROR("ALSelfContactSolver: block diagonal failed\n");
                d_al_pair_block_diag(al_view(lin), slots(lin), M3 ? M3->data() : nullptr, nn, fixed->data(), D, stream);
                static const bool f32_blocks = smesh::Env::read("SFEM_AL_JACOBI_F32", 1) != 0;
                if (f32_blocks) {
                    if (!jacobi32) {
                        no_mask = buffer<mask_t>(mask_count(3 * nn));
                        jacobi32 = MixedPrecisionShiftableBlockSymJacobi<real_t, float>::create(3, block_diag, no_mask, ExecutionContext(es, stream));
                        jacobi32->set_relaxation_parameter(1);
                        cg->set_preconditioner_op(jacobi32);
                    } else {
                        jacobi32->set_diag(block_diag);
                    }
                    return;
                }
                if (!jacobi) {
                    no_mask = buffer<mask_t>(mask_count(3 * nn));
                    jacobi  = ShiftableBlockSymJacobi<real_t>::create(3, block_diag, no_mask, ExecutionContext(es, stream));
                    jacobi->set_relaxation_parameter(1);
                    cg->set_preconditioner_op(jacobi);
                } else {
                    jacobi->set_diag(block_diag);
                }
                return;
            }
#endif

            const ptrdiff_t      n   = nn;
            const char* const    fx  = fixed->data();
            const real_t* const  m3  = M3->data();
            const real_t* const* lw  = lin.w->data();
            const int            npp = lin.nodes_per_pair;

            real_t* const D = block_diagonal_buffer();
            if (y) {
#pragma omp parallel for
                for (ptrdiff_t i = 0; i < 6 * n; ++i) D[i] = 0;
                f->set_tangent_projection(true);
                const int err = f->hessian_block_diag_sym(y, D);
                f->set_tangent_projection(false);
                if (err != SFEM_SUCCESS) SFEM_ERROR("ALSelfContactSolver: block diagonal failed\n");
            }

#pragma omp parallel for
            for (ptrdiff_t a = 0; a < n; ++a) {
                real_t B[9] = {0};
                for (int s = 0; s < 6; ++s) B[3 * SYM[s][0] + SYM[s][1]] = B[3 * SYM[s][1] + SYM[s][0]] = D[6 * a + s];
                const idx_t k = node_pc[a];
                for (count_t e = k < 0 ? 0 : pc_ptr[k]; k >= 0 && e < pc_ptr[k + 1]; ++e) {
                    const ptrdiff_t pc = pc_slot[e] / npp;
                    const int       l  = pc_slot[e] % npp;
                    const real_t    ww = lw[l][pc] * lw[l][pc];
                    for (int i = 0; i < 9; ++i) B[i] += ww * m3[9 * pc + i];
                }
                for (int i = 0; i < 3; ++i) {
                    if (!fx[3 * a + i]) continue;
                    for (int k = 0; k < 3; ++k) B[3 * i + k] = B[3 * k + i] = 0;
                    B[4 * i] = 1;
                }
                for (int s = 0; s < 6; ++s) D[6 * a + s] = B[3 * SYM[s][0] + SYM[s][1]];
            }

            if (!jacobi) {
                no_mask = create_host_buffer<mask_t>(mask_count(3 * n));
                std::fill(no_mask->data(), no_mask->data() + no_mask->size(), mask_t(0));
                jacobi = h_shiftable_block_sym_jacobi<real_t>(block_diag, no_mask);
                jacobi->set_relaxation_parameter(1);
                cg->set_preconditioner_op(jacobi);
            } else {
                jacobi->set_diag(block_diag);
            }
            if (fused) invert_block_diagonal();
        }

        /// jinv = the inverse of each node's symmetric 3 x 3 block of block_diag (cofactors), for the fused CG
        void invert_block_diagonal() {
            const ptrdiff_t n = nn;
            if (!jinv || (ptrdiff_t)jinv->size() != 6 * n) jinv = create_host_buffer<real_t>(6 * n);
            const real_t* const D  = block_diag->data();
            real_t* const       Di = jinv->data();
#pragma omp parallel for
            for (ptrdiff_t a = 0; a < n; ++a) {
                const real_t* const dd  = &D[6 * a];
                const real_t        c00 = dd[3] * dd[5] - dd[4] * dd[4], c01 = dd[2] * dd[4] - dd[1] * dd[5], c02 = dd[1] * dd[4] - dd[2] * dd[3];
                const real_t        c11 = dd[0] * dd[5] - dd[2] * dd[2], c12 = dd[1] * dd[2] - dd[0] * dd[4], c22 = dd[0] * dd[3] - dd[1] * dd[1];
                const real_t        det = dd[0] * c00 + dd[1] * c01 + dd[2] * c02;
                const real_t        s   = 1 / det;
                real_t* const       o   = &Di[6 * a];
                o[0] = c00 * s, o[1] = c01 * s, o[2] = c02 * s, o[3] = c11 * s, o[4] = c12 * s, o[5] = c22 * s;
            }
        }

        /// The thread's rows of y = A x (overwritten) and the team's x . A x
        real_t fused_apply_dot(const Team& team, TeamReduction<real_t, 1>& sums, const real_t* const SFEM_RESTRICT x, real_t* const SFEM_RESTRICT y) {
            if (qstore) {
                real_t part = 0;
                qstore->team_apply(team, x, y, true, &part);
                contact_team_apply(team, x, y, &part);
                f_parts[8 * (size_t)team.tid] = part;
                team.barrier();
                real_t sum = 0;
                for (int t = 0; t < team.threads; ++t) sum += f_parts[8 * (size_t)t];
                return sum;
            }
            const count_t* const rp = node_rowptr->data();
            const idx_t* const   ci = node_colidx->data();
            real_t               out[1];
            sums.sum(
                    team,
                    {real_t(0)},
                    false,
                    [&](const ptrdiff_t b, const ptrdiff_t e, real_t (&v)[1]) {
                        for (ptrdiff_t k = b; k < e; ++k) y[k] = 0;
                        if (f32) {
                            bsr_spmv_rows<count_t, idx_t, float, real_t>(b / 3, e / 3, 3, 3, rp, rp + 1, ci, values32->data(), real_t(1), x, y);
                        } else {
                            bsr_spmv_rows(b / 3, e / 3, 3, 3, rp, rp + 1, ci, values->data(), real_t(1), x, y);
                        }
                        real_t acc = v[0];
                        for (ptrdiff_t k = b; k < e; ++k) acc += x[k] * y[k];
                        v[0] = acc;
                    },
                    out);
            return out[0];
        }

        /// PCG with block Jacobi as sfem's ConjugateGradient runs it, its vector work fused into two passes per
        /// iteration. Returns the iterations; *negative whether it stopped on non-positive curvature.
        int fused_pcg(const real_t* const SFEM_RESTRICT b, real_t* const SFEM_RESTRICT x, bool* const negative) {
            SFEM_TRACE_SCOPE("ALSelfContactSolver::fused_pcg");
            const ptrdiff_t n = n_dofs();
            if (!f_r || (ptrdiff_t)f_r->size() != n) {
                f_r  = create_host_buffer<real_t>(n);
                f_z  = create_host_buffer<real_t>(n);
                f_p  = create_host_buffer<real_t>(n);
                f_Ap = create_host_buffer<real_t>(n);
            }
            team_reduction_buffer(f_sums, n);
            int nt = 1;
#ifdef _OPENMP
            nt = omp_get_max_threads();
#endif
            f_parts.assign(8 * (size_t)nt, 0);

            real_t* const SFEM_RESTRICT       r          = f_r->data();
            real_t* const SFEM_RESTRICT       z          = f_z->data();
            real_t* const SFEM_RESTRICT       pp         = f_p->data();
            real_t* const SFEM_RESTRICT       q          = f_Ap->data();
            const real_t* const SFEM_RESTRICT Di         = jinv->data();
            const real_t                      atol       = opts.atol, rtol = opts.rtol;
            const int                         max_it     = opts.max_it;
            int                               iterations = 0;
            bool                              neg        = false;

#pragma omp parallel
            {
                const Team               team = Team::current(n);
                TeamReduction<real_t, 1> sums(f_sums.data(), team_chunk_count(n), nullptr);

                const auto precondition = [&](const ptrdiff_t bb, const ptrdiff_t ee) {
                    real_t acc = 0;
                    for (ptrdiff_t i = bb; i < ee; i += 3) {
                        const real_t* const dd = &Di[2 * i];
                        const real_t        r0 = r[i], r1 = r[i + 1], r2 = r[i + 2];
                        z[i]                   = dd[0] * r0 + dd[1] * r1 + dd[2] * r2;
                        z[i + 1]               = dd[1] * r0 + dd[3] * r1 + dd[4] * r2;
                        z[i + 2]               = dd[2] * r0 + dd[4] * r1 + dd[5] * r2;
                        acc += r0 * z[i] + r1 * z[i + 1] + r2 * z[i + 2];
                    }
                    return acc;
                };

                real_t out[1];
                for (ptrdiff_t i = team.begin; i < team.end; ++i) x[i] = 0, r[i] = b[i];
                sums.sum(team, {real_t(0)}, false, [&](const ptrdiff_t bb, const ptrdiff_t ee, real_t (&v)[1]) { v[0] += precondition(bb, ee); }, out);
                const real_t rtz0 = out[0];
                real_t       rtz  = rtz0;
                int          it   = 0;
                bool         stop = rtz0 == 0, pending = false, mine_neg = false;
                real_t       alpha = 0;

                if (!stop) {
                    for (ptrdiff_t i = team.begin; i < team.end; ++i) pp[i] = z[i];
                    team.barrier();
                    const real_t ptAp = fused_apply_dot(team, sums, pp, q);
                    if (!(ptAp > 0)) {
                        const real_t s = rtz / std::abs(ptAp);
                        for (ptrdiff_t i = team.begin; i < team.end; ++i) x[i] = s * pp[i];
                        mine_neg = true;
                        stop     = true;
                    } else {
                        alpha   = rtz / ptAp;
                        pending = true;
                    }
                }

                for (; !stop && it < max_it; ++it) {
                    sums.sum(
                            team,
                            {real_t(0)},
                            false,
                            [&](const ptrdiff_t bb, const ptrdiff_t ee, real_t (&v)[1]) {
                                for (ptrdiff_t i = bb; i < ee; ++i) r[i] -= alpha * q[i];
                                v[0] += precondition(bb, ee);
                            },
                            out);
                    const real_t beta = out[0] / rtz;
                    rtz               = out[0];

                    for (ptrdiff_t i = team.begin; i < team.end; ++i) {
                        x[i] += alpha * pp[i];
                        pp[i] = z[i] + beta * pp[i];
                    }
                    pending = false;
                    team.barrier();

                    const real_t ptAp = fused_apply_dot(team, sums, pp, q);
                    if (!(ptAp > 0)) {
                        mine_neg = true;
                        break;
                    }
                    alpha   = rtz / ptAp;
                    pending = true;

                    const real_t anorm = std::sqrt(rtz);
                    if (anorm < atol || anorm / std::sqrt(rtz0) < rtol) break;
                }

                if (pending)
                    for (ptrdiff_t i = team.begin; i < team.end; ++i) x[i] += alpha * pp[i];
                if (team.leader()) {
                    iterations = it;
                    neg        = mine_neg;
                }
            }
            *negative = neg;
            return iterations;
        }

        real_t* block_diagonal_buffer() {
            if (!block_diag || (ptrdiff_t)block_diag->size() != 6 * nn) block_diag = buffer<real_t>(6 * nn);
            return block_diag->data();
        }

        void create_cg() {
            cg = sfem::create_cg<real_t>(A, es);
            cg->set_n_dofs(n_dofs());
            cg->set_verbose(opts.verbose > 2);
            cg->check_each = 25;
            cg->set_atol(opts.atol);
            cg->set_rtol(opts.rtol);
            cg->set_max_it(opts.max_it);
            cg->set_stop_on_negative_curvature(true);
        }

        /// Newton direction by PCG from p = 0, stopped at the first direction of non-positive curvature. Returns
        /// 1, or 2 if it stopped on negative curvature.
        int cg_direction() {
            SFEM_TRACE_SCOPE("ALSelfContactSolver::cg");
            const ptrdiff_t n = n_dofs();
            if (dev) {
                blas->copy(n, g->data(), rhs->data());
                blas->scal(n, -1, rhs->data());
                blas->zeros(n, p->data());
            } else {
                for (ptrdiff_t i = 0; i < n; ++i) {
                    rhs->data()[i] = -g->data()[i];
                    p->data()[i]   = 0;
                }
            }
            if (fused && jinv) {
                bool negative = false;
                linear_its += fused_pcg(rhs->data(), p->data(), &negative);
                return negative ? 2 : 1;
            }
            cg->apply(rhs->data(), p->data());
            linear_its += cg->iterations();
            return cg->negative_curvature() ? 2 : 1;
        }

        /// Newton direction p = -A^-1 g: CHOLMOD's Cholesky, LDL^T if that fails and indefinite is allowed.
        /// Returns 0 (failed), 1 (positive definite) or 2 (indefinite). With CG see cg_direction.
        int direction(const bool indefinite) {
            if (use_cg) return cg_direction();
#ifdef SFEM_ENABLE_CHOLMOD
            // The BSR blocks into CHOLMOD's array, in the scalar expansion's order (crs_graph_block_to_scalar)
            {
                const count_t* const rp  = node_rowptr->data();
                const real_t* const  v   = values->data();
                real_t* const        out = cholmod->values();
#pragma omp parallel for
                for (ptrdiff_t i = 0; i < nn; ++i) {
                    const count_t begin = rp[i], ncols = rp[i + 1] - rp[i];
                    for (int a = 0; a < 3; ++a) {
                        real_t* const dest = out + 9 * (ptrdiff_t)begin + 3 * (ptrdiff_t)ncols * a;
                        for (count_t k = begin; k < begin + ncols; ++k)
                            for (int b = 0; b < 3; ++b) dest[3 * (k - begin) + b] = v[9 * k + 3 * a + b];
                    }
                }
            }
            int kind = 1;
            if (!cholmod->factorise_cholesky()) {
                if (!indefinite || !cholmod->factorise_ldlt()) return 0;
                kind = 2;
            }
            const ptrdiff_t n = n_dofs();
            for (ptrdiff_t i = 0; i < n; ++i) rhs->data()[i] = -g->data()[i];
            cholmod->solve(rhs->data(), p->data());
            return kind;
#else
            (void)indefinite;
            return 0;
#endif
        }

        /// p^T A p on the assembled system
        real_t curvature() const {
            real_t* const q = Ap->data();
            if (dev) {
                blas->zeros(n_dofs(), q);
            } else {
                std::fill(q, q + n_dofs(), real_t(0));
            }
            A->apply(p->data(), q);
            return dot(p->data(), q);
        }

        // ------------------------------------------------------------------------------------ Lagrangian

        /// g = gradient of the Lagrangian at y (zero on the prescribed dofs), the pairs' kernels into M3 if
        /// asked; returns |g|
        real_t gradient(const ALLinearised& lin, const real_t* const x, const real_t* const SFEM_RESTRICT y, const real_t mu, const bool all_pairs, const bool kernels) {
            SFEM_TRACE_SCOPE("ALSelfContactSolver::gradient");
            const ptrdiff_t n  = n_dofs();
            real_t* const   gg = g->data();
            if (dev) {
                blas->zeros(n, gg);
            } else {
                std::fill(gg, gg + n, real_t(0));
            }
            f->update(y);
            if (f->gradient(y, gg) != SFEM_SUCCESS) SFEM_ERROR("ALSelfContactSolver: gradient failed\n");

            // The pairs' forces, then each node gathers its slots' in order (the sums of adding pair after pair)
            const ptrdiff_t np = std::max<ptrdiff_t>(lin.size, 1);
            if (!F || (ptrdiff_t)F->size() < 3 * np) F = buffer<real_t>(3 * np);
            if (kernels && (!M3 || (ptrdiff_t)M3->size() < 9 * np)) M3 = buffer<real_t>(9 * np);
#ifdef SFEM_ENABLE_CUDA
            if (dev) {
                const ALLinView v = al_view(lin);
                d_al_pair_forces(v, mu, opts.friction, all_pairs, x, u_n->data(), y, F->data(), kernels ? M3->data() : nullptr, stream);
                d_al_gather_forces(v, slots(lin), F->data(), gg, stream);
                return d_al_zero_fixed_norm(n, fixed->data(), gg, stream);
            }
#endif
            al_pair_forces(lin, mu, opts.friction, all_pairs, x, u_n->data(), y, F->data(), kernels ? M3->data() : nullptr);
            al_gather_forces(lin, slots(lin), F->data(), gg);

            const char* const fx = fixed->data();
            real_t            s  = 0;
            for (ptrdiff_t i = 0; i < n; ++i) {
                if (fx[i]) gg[i] = 0;
                s += gg[i] * gg[i];
            }
            return std::sqrt(s);
        }

        /// proto9.solve_subproblem: Newton on the Lagrangian (multipliers fixed) from y, until the first full
        /// step (the paper) or, with exact, until the gradient is below tol. The exact tangent is used until its
        /// step fails (not positive definite and no positive curvature along an LDL^T or truncated CG step, no
        /// descent, longer than newton_cap, or a line search below 1/64); then the projected one, taken back
        /// once after a full projected step.
        int subproblem(const ALLinearised& lin, const real_t* const x0, real_t* const SFEM_RESTRICT y, const real_t mu, const bool exact, const real_t radius, bool* const hit, real_t* const gnorm) {
            SFEM_TRACE_SCOPE("ALSelfContactSolver::subproblem");

            *hit = false;

            real_t* const pp = p->data();
            real_t* const xs = xtrial->data();
            const auto    L  = [&](const real_t* const z) { return bulk_value(z) + contact_energy(lin, mu, x0, z); };

            real_t E0 = L(y);
            *gnorm    = INFINITY;

            bool projected  = false;
            bool taken_back = false;

            for (int it = 0; it < opts.max_newton; ++it) {
                *gnorm = gradient(lin, x0, y, mu, !exact, true);
                if (*gnorm <= opts.tol) return it;

                bool jacobi_ready = false;
                if (use_cg && !projected) {
                    block_jacobi(y, lin);
                    jacobi_ready = true;
                }

                bool   ok    = false;
                real_t slope = INFINITY;
                if (!projected) {
                    assemble(y, false, lin);
                    const int kind = direction(true);
                    if (kind) {
                        slope = dot(g->data(), pp);
                        // Only a local, descending step with positive curvature along it: an indefinite tangent can
                        // descend far through parts of the surface outside the active set
                        ok = std::isfinite(slope) && slope < 0 && max_abs(pp) <= newton_cap;
                        if (ok && kind == 2) ok = curvature() > 0;
                    }
                    if (!ok) projected = true;
                }

                if (!ok) {
                    if (use_cg && !jacobi_ready && dev) {
                        block_jacobi(y, lin);
                        assemble(y, true, lin);
                    } else if (use_cg && !jacobi_ready) {
                        assemble(y, true, lin, block_diagonal_buffer());
                        block_jacobi(nullptr, lin);
                    } else {
                        assemble(y, true, lin);
                    }
                    if (!direction(false)) SFEM_ERROR("ALSelfContactSolver: projected tangent not positive definite\n");
                    slope = dot(g->data(), pp);
                }

                real_t r = 1, E1 = INFINITY;
                {
                    SFEM_TRACE_SCOPE("ALSelfContactSolver::line_search");
                    for (int ls = 0; ls < 40; ++ls) {
                        axpy_into(y, r, pp, xs);
                        E1 = L(xs);
                        if (E1 <= E0 + real_t(1e-4) * r * slope ||
                            (std::isfinite(E1) && std::abs(E1 - E0) <= real_t(1e-12) * std::max(real_t(1), std::abs(E0)))) {
                            break;
                        }
                        r /= 2;
                    }
                }

                if (opts.verbose > 1) {
                    printf("    newton %2d E0 %.10e |g| %.6e %s slope %.6e max|p| %.3e r %.4g E1 %.10e\n", it, E0, *gnorm, ok ? "exact" : "proj ", slope,
                           max_abs(pp), r, E1);
                }

                if (ok && r < real_t(1) / 64) {
                    projected = true;  // the line search failed on the exact tangent: again from y
                    continue;
                }

                // A full solve stays within radius of x: the last update is cut back to the boundary (bisection on
                // its length; radially if y was outside already) and the solve ends
                if (exact && radius > 0) {
                    axpy_into(y, r, pp, xs);
                    if (distance(xs, x0) > radius) {
                        const real_t dy = distance(y, x0);
                        if (dy >= radius) {
                            blend(x0, radius / dy, y, y);
                        } else {
                            real_t lo = 0, hi = r;
                            for (int b = 0; b < 30; ++b) {
                                const real_t mid = (lo + hi) / 2;
                                axpy_into(y, mid, pp, xs);
                                if (distance(xs, x0) <= radius) {
                                    lo = mid;
                                } else {
                                    hi = mid;
                                }
                            }
                            axpy(lo, pp, y);
                        }
                        *hit = true;
                        return it + 1;
                    }
                }

                axpy(r, pp, y);
                E0 = E1;

                if (projected && r == 1 && !taken_back) {
                    projected  = false;
                    taken_back = true;
                }

                if (r == 1 && !exact) {
                    if (opts.converge) *gnorm = gradient(lin, x0, y, mu, true, false);
                    return it + 1;
                }
            }

            return opts.max_newton;
        }
    };

    // ---------------------------------------------------------------------------------------- ALSelfContactSolver

    ALSelfContactSolver::ALSelfContactSolver() : impl_(std::make_unique<Impl>()) {}
    ALSelfContactSolver::~ALSelfContactSolver() = default;

    std::shared_ptr<ALSelfContactSolver> ALSelfContactSolver::create(const std::shared_ptr<Function>& f, const ALSelfContactOptions& options) {
        SFEM_TRACE_SCOPE("ALSelfContactSolver::create");

        auto       mesh = f->space()->mesh();
        const auto es   = f->execution_space();
        if (mesh->comm()->size() > 1 || mesh->n_blocks() != 1 || (mesh->element_type(0) != smesh::TET4 && mesh->element_type(0) != smesh::HEX8) ||
            mesh->spatial_dimension() != 3 || f->space()->block_size() != 3) {
            fprintf(stderr, "ALSelfContactSolver: a single block of TET4 or HEX8 elements in 3D, on one rank\n");
            return nullptr;
        }
        if (es == EXECUTION_SPACE_DEVICE) {
#ifndef SFEM_ENABLE_CUDA
            fprintf(stderr, "ALSelfContactSolver: a device function in a build without CUDA\n");
            return nullptr;
#endif
            if (options.linear == ALSelfContactOptions::Linear::CHOLMOD) {
                fprintf(stderr, "ALSelfContactSolver: on the device the linear solve is CG (not CHOLMOD)\n");
                return nullptr;
            }
            if (options.lookahead > 1 && options.lookahead_mode == ALSelfContactOptions::Lookahead::RELATIVE) {
                fprintf(stderr, "ALSelfContactSolver: on the device the look-ahead is absolute only\n");
                return nullptr;
            }
            if (mesh->element_type(0) == smesh::HEX8 && sizeof(idx_t) != 4) {
                fprintf(stderr, "ALSelfContactSolver: sccd's device queries on quad skins need 32-bit indices (SFEM_IDX_TYPE int32)\n");
                return nullptr;
            }
        }
        if (!(options.delta > 0) || !(options.tol > 0)) {
            fprintf(stderr, "ALSelfContactSolver: the offset delta and the tolerance tol must be positive\n");
            return nullptr;
        }
#ifndef SFEM_ENABLE_CHOLMOD
        if (options.linear == ALSelfContactOptions::Linear::CHOLMOD) {
            fprintf(stderr, "ALSelfContactSolver: CHOLMOD is not enabled (SFEM_ENABLE_CHOLMOD)\n");
            return nullptr;
        }
#endif

        auto  ret  = std::make_shared<ALSelfContactSolver>();
        auto& impl = *ret->impl_;
        impl.f     = f;
        impl.opts  = options;
        impl.es    = es;
        impl.dev   = es == EXECUTION_SPACE_DEVICE;
        impl.stream = ExecutionContext(es).stream();
        impl.blas   = sfem::blas<real_t>(ExecutionContext(es, impl.stream));
#ifdef SFEM_ENABLE_CUDA
        if (impl.dev) impl.dscratch = std::make_unique<ALDeviceScratch>();
#endif
        impl.nn    = mesh->n_nodes();
        impl.ne    = mesh->n_elements();
        impl.element_type = mesh->element_type(0);

        const ptrdiff_t nn = impl.nn, ne = impl.ne;
        impl.elements_host = mesh->elements(0);
        impl.X_host        = create_host_buffer<real_t>(3 * nn);
        impl.X             = impl.X_host;
        {
            const smesh::geom_t* const* const pts = mesh->points()->data();
            real_t* const                     XX  = impl.X->data();
            for (ptrdiff_t i = 0; i < nn; ++i)
                for (int d = 0; d < 3; ++d) XX[3 * i + d] = pts[d][i];
        }
        if (impl.element_type == smesh::HEX8) {
            // Positively oriented: the trilinear map's Jacobian at the corners and the centre, and at the Gauss points
            const idx_t* const* const ev = impl.elements_host->data();
            const real_t* const       XX = impl.X->data();
            for (ptrdiff_t e = 0; e < ne; ++e) {
                real_t xe[8][3], gq[8];
                for (int k = 0; k < 8; ++k)
                    for (int d = 0; d < 3; ++d) xe[k][d] = XX[3 * ev[k][e] + d];
                al_hex8_det_jacobian_gauss(xe, gq);
                bool ok = true;
                for (int at = 0; at < 9; ++at) ok = ok && al_hex8_det_jacobian(xe, at) > 0;
                for (int q = 0; q < 8; ++q) ok = ok && gq[q] > 0;
                if (!ok) {
                    fprintf(stderr, "ALSelfContactSolver: element %ld is not positively oriented\n", (long)e);
                    return nullptr;
                }
            }
        } else {
            impl.Dinv_host               = create_host_buffer<real_t>(9 * ne);
            impl.Dinv                    = impl.Dinv_host;
            const idx_t* const* const ev = impl.elements_host->data();
            const real_t* const       XX = impl.X->data();
            for (ptrdiff_t e = 0; e < ne; ++e) {
                real_t Dm[9];
                for (int k = 0; k < 3; ++k)
                    for (int d = 0; d < 3; ++d) Dm[d * 3 + k] = XX[3 * ev[k + 1][e] + d] - XX[3 * ev[0][e] + d];
                if (!(al_det3(Dm) > 0)) {
                    fprintf(stderr, "ALSelfContactSolver: element %ld is not positively oriented\n", (long)e);
                    return nullptr;
                }
                al_inv3(Dm, &impl.Dinv->data()[9 * e]);
            }
        }
        impl.elements = impl.elements_host;
        if (impl.dev) {
            impl.elements = mesh->block(0)->device_elements_SoA();
            impl.X        = smesh::to_device(impl.X_host);
            if (impl.Dinv_host) impl.Dinv = smesh::to_device(impl.Dinv_host);
        }
        impl.fixed = impl.buffer<char>(3 * nn);

        impl.committed = ALPairs::create(0, es);
        impl.pairs     = impl.committed;
        impl.u_n       = impl.buffer<real_t>(3 * nn);

        // Surface (skin) and sccd
        impl.surface         = smesh::skin(mesh);
        impl.surface_to_body = impl.surface->node_mapping();
        impl.faces           = impl.surface->elements(0);
        impl.sv.face_nodes   = (int)impl.faces->extent(0);
        if (impl.sv.face_nodes != 3 && impl.sv.face_nodes != 4) {
            fprintf(stderr, "ALSelfContactSolver: the skin has faces of %d nodes (triangles or quads expected)\n", impl.sv.face_nodes);
            return nullptr;
        }
        impl.ccd             = sccd::CCD<real_t>::create(impl.surface, es);
        impl.ccd->initialize();
        impl.edges      = impl.ccd->edges();
        impl.edges_host = impl.dev ? smesh::to_host(impl.edges) : impl.edges;
        impl.sv_host    = al_surface_view(impl.surface_to_body->data(), impl.faces->data(), impl.edges_host->data(), (int)impl.faces->extent(0));
        impl.sv         = impl.sv_host;
        if (impl.dev) {
            impl.to_body_dev = smesh::to_device(impl.surface_to_body);
            impl.faces_dev   = smesh::to_device(impl.faces);
            impl.sv          = al_surface_view(impl.to_body_dev->data(), impl.faces_dev->data(), impl.edges->data(), impl.sv_host.face_nodes);
        }

        const ptrdiff_t ns = impl.surface->n_nodes();
        impl.p0            = create_buffer<real_t>(3, ns, es);
        impl.p1            = create_buffer<real_t>(3, ns, es);
        impl.vertex_toi    = impl.buffer<real_t>(ns);

        // Median reference edge length (numpy convention for an even count)
        {
            const ptrdiff_t           n_edges = impl.edges->extent(1);
            const idx_t* const* const ev      = impl.edges_host->data();
            const idx_t* const        map     = impl.surface_to_body->data();
            const real_t* const       XX      = impl.X_host->data();
            std::vector<real_t>       len(n_edges);
            for (ptrdiff_t e = 0; e < n_edges; ++e) {
                real_t s = 0;
                for (int d = 0; d < 3; ++d) {
                    const real_t t = XX[3 * map[ev[1][e]] + d] - XX[3 * map[ev[0][e]] + d];
                    s += t * t;
                }
                len[e] = std::sqrt(s);
            }
            std::sort(len.begin(), len.end());
            impl.h = n_edges == 0 ? 0 : n_edges % 2 ? len[n_edges / 2] : (len[n_edges / 2 - 1] + len[n_edges / 2]) / 2;
        }
        impl.newton_cap = impl.h / 4;
        impl.tol_len    = options.tol_len_rel * options.delta;

        for (auto* b : {&impl.g, &impl.p, &impl.rhs, &impl.xtrial, &impl.xh, &impl.xa, &impl.d, &impl.d_prev, &impl.Ap, &impl.pos}) *b = impl.buffer<real_t>(3 * nn);

        // Direct solves on small systems, CG on large ones (sparse Cholesky fill grows faster than the dofs)
        auto linear = options.linear;
        if (linear == ALSelfContactOptions::Linear::AUTO && impl.dev) {
            linear = ALSelfContactOptions::Linear::CG;
        } else if (linear == ALSelfContactOptions::Linear::AUTO) {
#ifdef SFEM_ENABLE_CHOLMOD
            linear = 3 * nn >= options.cg_min_dofs ? ALSelfContactOptions::Linear::CG : ALSelfContactOptions::Linear::CHOLMOD;
#else
            linear = ALSelfContactOptions::Linear::CG;
#endif
        }
        if (linear == ALSelfContactOptions::Linear::CG) {
            using S      = ALSelfContactOptions::Storage;
            impl.use_cg  = true;
            impl.qbits   = options.storage == S::QBSR16 ? 16 : options.storage == S::QBSR8 ? 8 : options.storage == S::QBSR32 ? 32 : 0;
            impl.f32     = options.storage == S::F32;
            impl.fused   = options.fused && !impl.dev;  // the fused CG is the host's team region
        } else {
#ifdef SFEM_ENABLE_CHOLMOD
            impl.cholmod = CholmodSolver::create();
#endif
        }
        impl.opts.linear = linear;
        return ret;
    }

    int ALSelfContactSolver::set_start(const real_t* const u) {
        impl_->copy(u, impl_->u_n->data());
        return SFEM_SUCCESS;
    }

    const ALSelfContactStats& ALSelfContactSolver::stats() const { return impl_->stats; }
    std::shared_ptr<ALPairs>  ALSelfContactSolver::pairs() const { return impl_->committed; }
    real_t                    ALSelfContactSolver::median_edge_length() const { return impl_->h; }

    NonlinearReport ALSelfContactSolver::solve(const StepContext& context, real_t* const u) {
        SFEM_TRACE_SCOPE("ALSelfContactSolver::solve");

        auto&                       impl   = *impl_;
        const ALSelfContactOptions& params = impl.opts;
        const ptrdiff_t             n      = impl.n_dofs();
        NonlinearReport             report;

        impl.scheme = context.scheme;
        if (!impl.scheme || !impl.scheme->inertia_op()) {
            fprintf(stderr, "ALSelfContactSolver: the step needs a time scheme with an inertia (dynamics.scheme bdf2)\n");
            report.status = NonlinearReport::Status::STEP_FAILED;
            return report;
        }

        // The prescribed dofs, from the function's constraints
#ifdef SFEM_ENABLE_CUDA
        if (impl.dev) {
            if (!impl.constrained) impl.constrained = impl.buffer<real_t>(n);
            impl.blas->zeros(n, impl.constrained->data());
            impl.f->set_value_to_constrained_dofs(1, impl.constrained->data());
            d_al_fixed_from_values(n, impl.constrained->data(), impl.fixed->data(), impl.stream);
            impl.n_fixed_dofs = d_al_fixed_dofs(n, impl.fixed->data(), *impl.dscratch, impl.fixed_dofs, impl.stream);
        } else
#endif
        {
            auto mask = create_host_buffer<mask_t>(mask_count(n));
            std::fill(mask->data(), mask->data() + mask->size(), mask_t(0));
            impl.f->constraints_mask(mask->data());
            char* const fx = impl.fixed->data();
            for (ptrdiff_t i = 0; i < n; ++i) fx[i] = mask_get(i, mask->data()) ? 1 : 0;
        }

        // The start with the step's prescribed values; one that inverts an element is NON_FINITE after no
        // iterations, which the Stepper retries from the last state
        impl.f->apply_constraints(u);
        if (!(impl.min_det_jacobian(u) > 0)) {
            report.status = NonlinearReport::Status::NON_FINITE;
            return report;
        }

        // From the committed pairs: a retried step does not see the failed attempt's
        impl.pairs        = impl.committed->clone(impl.stream);
        const real_t* xn  = impl.u_n->data();
        real_t* const x   = impl.pos->data();
        real_t* const xh  = impl.xh->data();
        real_t* const xa  = impl.xa->data();
        real_t* const d   = impl.d->data();
        real_t* const dp  = impl.d_prev->data();
        impl.copy(xn, x);
        impl.copy(u, xh);

        // Penalty from the conditioning: C_mu max diag of the projected tangent at the step's start
        real_t mu = 0;
        {
            real_t* const D = impl.block_diagonal_buffer();
            if (impl.dev) {
                impl.blas->zeros(6 * impl.nn, D);
            } else {
                std::fill(D, D + 6 * impl.nn, real_t(0));
            }
            impl.f->set_tangent_projection(true);
            const int err = impl.f->hessian_block_diag_sym(xn, D);
            impl.f->set_tangent_projection(false);
            if (err != SFEM_SUCCESS) {
                report.status = NonlinearReport::Status::STEP_FAILED;
                return report;
            }
            real_t dmax = 0;
#ifdef SFEM_ENABLE_CUDA
            if (impl.dev) dmax = d_al_max_block_diagonal(impl.nn, D, impl.stream);
#endif
            for (ptrdiff_t a = 0; !impl.dev && a < impl.nn; ++a) dmax = std::max({dmax, D[6 * a], D[6 * a + 3], D[6 * a + 5]});
            mu = params.C_mu * dmax;
        }

        ALSelfContactStats info;
        const long         linear_its0 = impl.linear_its;
        real_t             beta = 1, alpha = 0, prev = INFINITY, mu0 = mu, alpha_prev = 0;
        bool               free = false, have_prev = false, softened = false, have_xh_last = false;
        int                floored = 0;

        const real_t radius_min = params.delta, radius_max = impl.h;
        real_t       radius     = params.trust_radius > 0 ? params.trust_radius * impl.h : 0;

        const ptrdiff_t pairs_cap = params.pair_growth > 0 ? ptrdiff_t(params.pair_growth * std::max<ptrdiff_t>(impl.pairs->size, 10000)) : PTRDIFF_MAX;

        for (int k = 0; k < params.max_outer; ++k) {
            auto lin = impl.linearise(x);
            impl.build_pattern(lin);

            const bool exact = params.converge && free;
            real_t     gn;
            bool       hit = false;
            const int  nit = impl.subproblem(lin, x, xh, mu, exact, radius, &hit, &gn);

            impl.active = impl.buffer<int>(lin.size);
            real_t    dn, dtn;
            ptrdiff_t n_active = 0;
            real_t    cmin     = 0;
#ifdef SFEM_ENABLE_CUDA
            if (impl.dev) {
                const ALLinView v = al_view(lin);
                d_al_update_multipliers(v, mu, params.friction, x, xn, xh, &dn, &dtn, impl.active->data(), impl.stream);
                d_al_store_multipliers(v, impl.active->data(), params.Gamma, al_view(*impl.pairs), impl.stream);
                d_al_gap_stats(v, impl.active->data(), x, xn, xh, &n_active, &cmin, impl.stream);
            } else
#endif
            {
                al_update_multipliers(lin, mu, params.friction, x, xn, xh, &dn, &dtn, impl.active->data());
                al_store_multipliers(lin, impl.active->data(), params.Gamma, *impl.pairs);
                al_gap_stats(lin, impl.active->data(), x, xn, xh, &n_active, &cmin);
            }

            // CCD on x -> xh, then halving on inversion. Look-ahead (times always measured on x -> xh): absolute,
            // CCD on x -> x + s (xh - x); relative, the impacts up to s ETOI, CCD beyond xh only if that is past 1.
            SharedBuffer<int>    c_kind;
            SharedBuffer<idx_t>  c_first, c_second;
            SharedBuffer<real_t> c_toi;
            const real_t         s_ahead    = std::max(params.lookahead, real_t(1));
            const bool           relative   = params.lookahead_mode == ALSelfContactOptions::Lookahead::RELATIVE;
            real_t               vertex_cap = 1;
            ptrdiff_t            n_impacts;
            auto                 ccd_to = [&](const real_t w) {  // CCD on x -> x + w (xh - x), times scaled by w
                real_t* const xe = impl.xtrial->data();
                impl.blend(x, w, xh, xe);
                n_impacts = impl.impacts(x, xe, c_kind, c_first, c_second, c_toi);
                if (impl.dev) {
                    if (n_impacts) impl.blas->scal(n_impacts, w, c_toi->data());
                } else {
                    for (ptrdiff_t c = 0; c < n_impacts; ++c) c_toi->data()[c] *= w;
                }
            };
            if (!relative && s_ahead > 1) {
                ccd_to(s_ahead);
            } else {
                n_impacts = impl.impacts(x, xh, c_kind, c_first, c_second, c_toi);
                if (relative && s_ahead > 1) {
                    real_t etoi = 1;
                    for (ptrdiff_t c = 0; c < n_impacts; ++c) etoi = std::min(etoi, c_toi->data()[c]);
                    const real_t window = s_ahead * etoi;
                    if (window > 1) {
                        ccd_to(window);
                    } else {
                        ptrdiff_t m = 0;  // the impacts in the window, in their order
                        for (ptrdiff_t c = 0; c < n_impacts; ++c) {
                            if (!(c_toi->data()[c] <= window)) continue;
                            c_kind->data()[m]   = c_kind->data()[c];
                            c_first->data()[m]  = c_first->data()[c];
                            c_second->data()[m] = c_second->data()[c];
                            c_toi->data()[m]    = c_toi->data()[c];
                            m++;
                        }
                        n_impacts = m;
                    }
                    vertex_cap = window;
                }
            }

            alpha = 1;
#ifdef SFEM_ENABLE_CUDA
            if (impl.dev) {  // the earliest time, if at most 1, is the earliest of those at most 1
                const real_t t0 = d_al_min(n_impacts, c_toi->data(), INFINITY, impl.stream);
                if (t0 <= 1) alpha = std::min(alpha, params.ccd_fraction * t0);
            }
#endif
            for (ptrdiff_t c = 0; !impl.dev && c < n_impacts; ++c)
                if (c_toi->data()[c] <= 1) alpha = std::min(alpha, params.ccd_fraction * c_toi->data()[c]);
            while (alpha > 0) {
                impl.blend(x, alpha, xh, xa);
                if (impl.min_det_jacobian(xa) > 0) break;
                alpha /= 2;
            }

            const int added = impl.update_active_set(n_impacts, c_kind, c_first, c_second, c_toi, vertex_cap);
            free            = alpha == 1;

            if (hit) {
                info.trust_hits++;
                if (params.trust_adaptive) radius = (!free || added > 0) ? std::max(radius / 2, radius_min) : std::min(radius * 2, radius_max);
            }

            if (impl.dev) {
                impl.blas->zaxpby(n, 1, xh, -1, x, d);
            } else {
                for (ptrdiff_t i = 0; i < n; ++i) d[i] = xh[i] - x[i];
            }

            // Once caught up, x is a fixed point of x -> xh(x): secant slope sl ~ lambda - 1 along d, alpha = -1 / sl
            // when the map oscillates
            const real_t omega_min = 0.05;
            real_t       omega     = 1;
            bool         clipped   = false;
            if (exact && free && have_prev) {
                real_t num = 0, den = 0;
#ifdef SFEM_ENABLE_CUDA
                if (impl.dev) d_al_secant(n, d, dp, &num, &den, impl.stream);
#endif
                for (ptrdiff_t i = 0; !impl.dev && i < n; ++i) {
                    num += (d[i] - dp[i]) * dp[i];
                    den += dp[i] * dp[i];
                }
                const real_t sl = num / (alpha_prev * den + real_t(1e-300));
                if (sl < -1) {
                    clipped = -1 / sl < omega_min;
                    omega   = std::max(omega_min, -1 / sl);
                }
            }
            floored = clipped ? floored + 1 : 0;

            if (exact && free) {
                alpha = omega;
                impl.copy(d, dp);
                alpha_prev = alpha;
                have_prev  = true;
            } else {
                have_prev = false;
            }

            real_t caught = 0, ref = 0;
#ifdef SFEM_ENABLE_CUDA
            if (impl.dev) {
                caught = d_al_move_toward(n, x, xh, alpha, impl.stream);
                ref    = d_al_max(lin.size, lin.lambda->data(), 0, impl.stream);
            }
#endif
            for (ptrdiff_t i = 0; !impl.dev && i < n; ++i) {
                x[i] += alpha * (xh[i] - x[i]);
                caught = std::max(caught, std::abs(xh[i] - x[i]));
            }

            if (k + 1 >= params.kmin) beta *= 1 - alpha;

            for (ptrdiff_t i = 0; !impl.dev && i < lin.size; ++i) ref = std::max(ref, lin.lambda->data()[i]);
            ref = std::max(ref, real_t(1e-300));

            info.outer = k + 1;
            info.newton += nit;
            info.added += added;

            const real_t change              = std::max(dn, dtn);
            const bool   settled_multipliers = change <= params.tol_rel * ref || change / mu <= impl.tol_len;
            const bool   settled = (free && caught <= impl.tol_len && added == 0 && gn <= 10 * params.tol && settled_multipliers) ||
                                 (lin.size == 0 && free && caught <= impl.tol_len && gn <= 10 * params.tol);

            if (params.verbose) {
                printf("  k %3d Newton %2d |g| %.1e pairs %4ld active %4d added %3d alpha %.3f beta %.1e dlam/lam %.1e dlt/lam %.1e min c %.1e mu %.2e "
                       "|xh-x| %.1e%s\n",
                       k + 1, nit, gn, (long)lin.size, (int)n_active, added, alpha, beta, dn / ref, dtn / ref, cmin, mu, caught, hit ? " TR" : "");
                if (hit) printf("  trust radius %.2e\n", radius);
                fflush(stdout);
            }

            if (beta < params.eps && (!params.converge || settled)) {
                info.converged = true;
                break;
            }

            if (impl.pairs->size > pairs_cap) {
                if (params.verbose) printf("  pairs %ld > %ld: giving the step up\n", (long)impl.pairs->size, (long)pairs_cap);
                info.pair_blowup = true;
                break;
            }

            // Exact multiplier steps contract like 1 / (1 + mu sigma) on the soft modes: raise mu when slow
            const real_t cur = change / ref;
            if (params.mu_balance > 0) {
                const bool have = have_xh_last;
                if (!impl.xh_last) impl.xh_last = impl.buffer<real_t>(n);
                real_t* const last  = impl.xh_last->data();
                real_t        moved = 0;
#ifdef SFEM_ENABLE_CUDA
                if (impl.dev && have) moved = d_al_max_abs_diff(n, xh, last, impl.stream);
#endif
                for (ptrdiff_t i = 0; !impl.dev && have && i < n; ++i) moved = std::max(moved, std::abs(xh[i] - last[i]));
                impl.copy(xh, last);
                have_xh_last = true;

                const real_t primal = change / mu, eta = params.mu_balance;
                real_t       mu_new = mu;
                if (have && primal > eta * moved && mu < params.mu_grow * mu0) mu_new = 2 * mu;
                if (have && moved > eta * primal && mu > params.mu_balance_min * mu0) mu_new = mu / 2;
                if (params.verbose) printf("  balance: primal %.1e dual %.1e mu %.2e -> %.2e\n", primal, moved, mu, exact ? mu_new : mu);
                if (exact && mu_new != mu) {
                    mu        = mu_new;
                    have_prev = false;
                    info.mu_balanced++;
                }
            } else if (exact && !softened && cur > params.mu_slow * prev && mu < params.mu_grow * mu0) {
                mu *= 2;
            }
            // A map that keeps cycling has no fixed point at this mu: scale it by mu_stall_factor and restart the
            // secant estimate
            if (params.mu_stall > 0 && floored >= params.mu_stall) {
                const real_t fct    = params.mu_stall_factor;
                const real_t mu_new = fct > 1 ? std::min(fct * mu, params.mu_stall_max * mu0) : std::max(fct * mu, params.mu_balance_min * mu0);
                floored             = 0;
                if (mu_new != mu) {
                    mu        = mu_new;
                    have_prev = false;
                    softened  = softened || fct < 1;
                    info.mu_stalls++;
                    if (params.verbose) printf("  stalled: mu -> %.2e\n", mu);
                }
            }
            prev = exact ? cur : INFINITY;
        }

        info.n_pairs  = impl.pairs->size;
        info.n_active = 0;
#ifdef SFEM_ENABLE_CUDA
        if (impl.dev) info.n_active = d_al_count_positive(impl.pairs->size, impl.pairs->lambda->data(), impl.stream);
#endif
        for (ptrdiff_t i = 0; !impl.dev && i < impl.pairs->size; ++i) info.n_active += impl.pairs->lambda->data()[i] > 0;
        if (impl.pairs->size) {
            auto   lin = impl.linearise(x);
            real_t m   = INFINITY;
#ifdef SFEM_ENABLE_CUDA
            if (impl.dev) m = d_al_min(lin.size, lin.c0->data(), INFINITY, impl.stream) + params.delta;
#endif
            for (ptrdiff_t i = 0; !impl.dev && i < lin.size; ++i) m = std::min(m, lin.c0->data()[i] + params.delta);
            info.min_distance = m;
        } else {
            info.min_distance = NAN;
        }
        info.mu         = mu;
        info.beta       = beta;
        info.linear_its = impl.linear_its - linear_its0;
        info.crossings  = impl.stats.crossings;
        info.inverted   = impl.stats.inverted;
        impl.stats      = info;

        // The step's solution is the path
        impl.copy(x, u);
        report.iterations        = info.outer;
        report.linear_iterations = (int)info.linear_its;
        report.status            = info.converged     ? NonlinearReport::Status::CONVERGED
                                   : info.pair_blowup ? NonlinearReport::Status::STEP_FAILED
                                                      : NonlinearReport::Status::MAX_IT;
        return report;
    }

    void ALSelfContactSolver::account(MemoryLedger& ledger) const {
        using C          = MemoryLedger;
        const auto& impl = *impl_;
        const auto  host = smesh::MEMORY_SPACE_HOST;
        // The system
        ledger.add(C::TANGENT_VALUES, impl.values);
        ledger.add(C::TANGENT_VALUES, impl.values32);
        if (impl.qstore) ledger.add(C::TANGENT_VALUES, impl.qstore->bytes(), impl.dev ? smesh::MEMORY_SPACE_DEVICE : host);
        if (!impl.elem_graph || impl.node_rowptr != impl.elem_graph->rowptr()) {  // the space's graph is the space's
            ledger.add(C::TANGENT_STRUCTURE, impl.node_rowptr);
            ledger.add(C::TANGENT_STRUCTURE, impl.node_colidx);
        }
#ifdef SFEM_ENABLE_CHOLMOD
        ledger.add(C::TANGENT_STRUCTURE, impl.chol_rowptr);
        ledger.add(C::TANGENT_STRUCTURE, impl.chol_colidx);
#endif
        // The pairs' slots by node and the union graph's rows of their nodes
        ledger.add(C::TANGENT_STRUCTURE,
                   impl.pc_entries.capacity() * sizeof(std::pair<idx_t, idx_t>) + impl.pc_nodes.capacity() * sizeof(idx_t) +
                           impl.pc_ptr.capacity() * sizeof(count_t) + impl.pc_slot.capacity() * sizeof(idx_t) +
                           impl.node_pc.capacity() * sizeof(idx_t) + impl.merged.capacity() * sizeof(idx_t) +
                           (impl.merged_ptr.capacity() + impl.merged_len.capacity() + impl.next_rowptr.capacity()) * sizeof(count_t),
                   host);
        ledger.add(C::TANGENT_WORK, impl.qdiag);
        ledger.add(C::TANGENT_WORK, impl.pc_u.capacity() * sizeof(real_t), host);
        // The body's reference geometry (on the device and its host copies)
        ledger.add(C::GEOMETRY, impl.X);
        ledger.add(C::GEOMETRY, impl.Dinv);
        if (impl.dev) {
            ledger.add(C::GEOMETRY, impl.X_host);
            ledger.add(C::GEOMETRY, impl.Dinv_host);
            ledger.add(C::CONTACT, impl.edges_host);
            ledger.add(C::CONTACT, impl.to_body_dev);
            ledger.add(C::CONTACT, impl.faces_dev);
        }
        // The device's system: the function's tangent, the pairs' products and slots, the bookkeeping's scratch
        if (impl.tangent) impl.tangent->account(ledger);
        ledger.add(C::STEP, impl.constrained);
        ledger.add(C::STEP, impl.xh_last);
#ifdef SFEM_ENABLE_CUDA
        if (impl.dscratch) ledger.add(C::TANGENT_WORK, impl.dscratch->bytes(), smesh::MEMORY_SPACE_DEVICE);
        ledger.add(C::TANGENT_STRUCTURE, impl.dslots.bytes(), smesh::MEMORY_SPACE_DEVICE);
        ledger.add(C::STEP, impl.fixed_dofs);
#endif
        // The step: the preconditioner, the CG's and the Newton's vectors
        for (auto* b : {&impl.block_diag, &impl.jinv, &impl.f_r, &impl.f_z, &impl.f_p, &impl.f_Ap, &impl.M3, &impl.F, &impl.g, &impl.p, &impl.rhs,
                        &impl.xtrial, &impl.xh, &impl.xa, &impl.d, &impl.d_prev, &impl.Ap, &impl.pos}) {
            ledger.add(C::STEP, *b);
        }
        ledger.add(C::STEP, impl.fixed);
        ledger.add(C::STEP, impl.active);
        ledger.add(C::STEP, impl.no_mask);
        // The contact: the surface, the CCD's positions, the committed state and the pairs
        ledger.add(C::CONTACT, impl.surface_to_body);
        ledger.add(C::CONTACT, impl.faces);
        ledger.add(C::CONTACT, impl.edges);
        ledger.add(C::CONTACT, impl.p0);
        ledger.add(C::CONTACT, impl.p1);
        ledger.add(C::CONTACT, impl.vertex_toi);
        ledger.add(C::CONTACT, impl.u_n);
        for (auto& set : {impl.committed, impl.pairs}) {
            if (!set) continue;
            ledger.add(C::CONTACT, set->kind);
            ledger.add(C::CONTACT, set->first);
            ledger.add(C::CONTACT, set->second);
            ledger.add(C::CONTACT, set->lambda);
            ledger.add(C::CONTACT, set->lambda_t);
            ledger.add(C::CONTACT, set->gamma);
        }
    }

    int ALSelfContactSolver::commit(const real_t* const u) {
        auto& impl = *impl_;
        impl.copy(u, impl.u_n->data());
        impl.committed = impl.pairs;
        if (!impl.opts.check_intersections) return SFEM_SUCCESS;
        intersections(u, &impl.stats.crossings, &impl.stats.inverted);
        if (impl.stats.crossings || impl.stats.inverted) {
            fprintf(stderr, "ALSelfContactSolver: %ld surface crossings, %ld inverted elements\n", (long)impl.stats.crossings,
                    (long)impl.stats.inverted);
            return SFEM_FAILURE;
        }
        return SFEM_SUCCESS;
    }

    int ALSelfContactSolver::intersections(const real_t* const u, ptrdiff_t* const n_crossings, ptrdiff_t* const n_inverted) const {
        SFEM_TRACE_SCOPE("ALSelfContactSolver::intersections");

        const auto&               impl    = *impl_;
        const ptrdiff_t           n_faces = impl.faces->extent(1);
        const ptrdiff_t           n_edges = impl.edges_host->extent(1);
        const real_t              tol     = real_t(1e-9) * impl.h * impl.h * impl.h;  // triangles: on the signed volumes
        const real_t              qtol    = real_t(1e-12) * impl.h;                   // quads

#ifdef SFEM_ENABLE_CUDA
        // On the device: the same sweep and tests in kernels, the elements' determinants beside them
        if (impl.dev) {
            *n_crossings = d_al_count_crossings(impl.sv, n_faces, n_edges, impl.X->data(), u, tol, qtol, *impl.dscratch, impl.stream);
            *n_crossings += face_intersections(u);
            impl.min_det_jacobian(u, n_inverted);
            return SFEM_SUCCESS;
        }
#endif
        const idx_t* const* const fv      = impl.faces->data();
        const idx_t* const* const ev      = impl.edges_host->data();
        const idx_t* const        map     = impl.surface_to_body->data();
        const real_t* const       XX      = impl.X_host->data();

        const real_t* const uh = u;

        // Positions of the surface's vertices (body numbering, AoS, only those read)
        std::vector<real_t> xs(3 * impl.nn);
        const ptrdiff_t     ns = impl.surface->n_nodes();
#pragma omp parallel for
        for (ptrdiff_t i = 0; i < ns; ++i)
            for (int d = 0; d < 3; ++d) xs[3 * map[i] + d] = XX[3 * map[i] + d] + uh[3 * map[i] + d];
        const real_t* const x = xs.data();

        // The faces' boxes swept along sccd's axis (the largest variance of the centres); an edge meets the faces
        // whose box starts within [edge min - widest face, edge max]
        auto    boxes = create_host_buffer<real_t>(6 * std::max<ptrdiff_t>(n_faces, 1));
        real_t* bx[6];
        for (int r = 0; r < 6; ++r) bx[r] = boxes->data() + r * n_faces;
        const int nf = impl.sv.face_nodes;
#pragma omp parallel for
        for (ptrdiff_t fc = 0; fc < n_faces; ++fc) {
            for (int d = 0; d < 3; ++d) {
                real_t lo = INFINITY, hi = -INFINITY;
                for (int j = 0; j < nf; ++j) {
                    lo = std::min(lo, x[3 * map[fv[j][fc]] + d]);
                    hi = std::max(hi, x[3 * map[fv[j][fc]] + d]);
                }
                bx[d][fc]     = lo;
                bx[3 + d][fc] = hi;
            }
        }
        const int axis = sccd::choose_axis<real_t>(n_faces, bx);

        std::vector<idx_t> ord(n_faces);
        real_t             width = 0;
        for (ptrdiff_t fc = 0; fc < n_faces; ++fc) {
            ord[fc] = (idx_t)fc;
            width   = std::max(width, bx[3 + axis][fc] - bx[axis][fc]);
        }
        const real_t* const fm = bx[axis];
        std::sort(ord.begin(), ord.end(), [&](const idx_t a, const idx_t b) { return fm[a] < fm[b]; });
        std::vector<real_t> sm(n_faces);
        for (ptrdiff_t i = 0; i < n_faces; ++i) sm[i] = fm[ord[i]];

        ptrdiff_t count = 0;
#pragma omp parallel for reduction(+ : count)
        for (ptrdiff_t e = 0; e < n_edges; ++e) {
            const idx_t         a = map[ev[0][e]], b = map[ev[1][e]];
            const real_t* const P = &x[3 * a];
            const real_t* const Q = &x[3 * b];
            real_t              elo[3], ehi[3];
            for (int d = 0; d < 3; ++d) {
                elo[d] = std::min(P[d], Q[d]);
                ehi[d] = std::max(P[d], Q[d]);
            }
            const ptrdiff_t begin = std::lower_bound(sm.begin(), sm.end(), elo[axis] - width) - sm.begin();
            for (ptrdiff_t i = begin; i < n_faces && sm[i] <= ehi[axis]; ++i) {
                const idx_t fc = ord[i];
                idx_t       fn[4];
                bool        shared = false;
                for (int j = 0; j < nf; ++j) {
                    fn[j]  = map[fv[j][fc]];
                    shared = shared || fn[j] == a || fn[j] == b;
                }
                if (shared) continue;
                bool overlap = true;
                for (int d = 0; d < 3 && overlap; ++d) overlap = !(bx[3 + d][fc] < elo[d] || bx[d][fc] > ehi[d]);
                if (!overlap) continue;
                if (nf == 4 ? al_segment_crosses_quad(P, Q, &x[3 * fn[0]], &x[3 * fn[1]], &x[3 * fn[2]], &x[3 * fn[3]], qtol)
                            : al_segment_crosses_triangle(P, Q, &x[3 * fn[0]], &x[3 * fn[1]], &x[3 * fn[2]], tol)) {
                    count++;
                }
            }
        }

        *n_crossings = count + face_intersections(u);
        impl.min_det_jacobian_host(uh, n_inverted);
        return SFEM_SUCCESS;
    }

    ptrdiff_t ALSelfContactSolver::face_intersections(const real_t* const u) const {
        const auto& impl = *impl_;
        if (!impl.face_face()) return 0;
        SFEM_TRACE_SCOPE("ALSelfContactSolver::face_intersections");

        // Two curved faces can cut each other along a closed loop no edge crosses: sccd's face-face test at u
        // (pairs sharing no node), to within 1e-6 h; one it cannot decide within its budget (faces touching
        // to within a sliver) counts as intersecting
        const ptrdiff_t ns = impl.surface->n_nodes();
#ifdef SFEM_ENABLE_CUDA
        if (impl.dev) {
            d_al_surface_positions(ns, impl.to_body_dev->data(), impl.X->data(), u, u, impl.p0->data(), impl.p1->data(), impl.stream);
            d_al_synchronize(impl.stream);
        } else
#endif
        {
            const idx_t* const  map = impl.surface_to_body->data();
            const real_t* const XX  = impl.X->data();
            real_t** const      q0  = impl.p0->data();
#pragma omp parallel for
            for (ptrdiff_t i = 0; i < ns; ++i)
                for (int d = 0; d < 3; ++d) q0[d][i] = XX[3 * map[i] + d] + u[3 * map[i] + d];
        }
        ptrdiff_t       undecided = 0;
        const ptrdiff_t n         = impl.ccd->count_face_face_intersections(impl.p0, sccd::ff::kMaxDepth, real_t(1e-6) * impl.h, &undecided);
        if (n || undecided) {
            fprintf(stderr, "ALSelfContactSolver: %ld intersecting surface faces, %ld undecided\n", (long)n, (long)undecided);
        }
        return n + undecided;
    }

    // ---------------------------------------------------------------------------------------- checkpoints

    int ALSelfContactSolver::write_state(Checkpoint& c) const {
        const auto&    impl = *impl_;
        const auto     Ph   = impl.committed->to(EXECUTION_SPACE_HOST);  // the device's pairs come over
        impl_->checkpoint_pairs = Ph;                                       // read when the file is written
        const ALPairs& P    = *Ph;
        const size_t   n = (size_t)impl.n_dofs(), K = (size_t)P.size;
        const auto     host = MEMORY_SPACE_HOST;
        int            err  = c.put_numbers("al_self", {{"n_dofs", (double)n}, {"n_pairs", (double)K}});
        err                 = err || c.put_bytes("al_self.u_n", impl.u_n->data(), n * sizeof(real_t), impl.u_n->mem_space());
        err                 = err || c.put_bytes("al_self.kind", P.kind->data(), K * sizeof(int), host);
        err                 = err || c.put_bytes("al_self.first", P.first->data(), K * sizeof(idx_t), host);
        err                 = err || c.put_bytes("al_self.second", P.second->data(), K * sizeof(idx_t), host);
        err                 = err || c.put_bytes("al_self.lambda", P.lambda->data(), K * sizeof(real_t), host);
        for (int d = 0; d < 3; ++d) err = err || c.put_bytes("al_self.lambda_t" + std::to_string(d), P.lambda_t->data()[d], K * sizeof(real_t), host);
        err = err || c.put_bytes("al_self.gamma", P.gamma->data(), K * sizeof(real_t), host);
        return err ? SFEM_FAILURE : SFEM_SUCCESS;
    }

    int ALSelfContactSolver::read_state(const Checkpoint& c) {
        auto&                         impl = *impl_;
        std::map<std::string, double> numbers;
        double                        nd = 0, np = 0;
        if (c.get_numbers("al_self", numbers) || checkpoint_number(numbers, "n_dofs", &nd) || checkpoint_number(numbers, "n_pairs", &np) ||
            (ptrdiff_t)nd != impl.n_dofs()) {
            fprintf(stderr, "ALSelfContactSolver: %s holds no self-contact state of this mesh\n", c.file().c_str());
            return SFEM_FAILURE;
        }
        const ptrdiff_t K    = (ptrdiff_t)np;
        auto            P    = ALPairs::create(K);
        const auto      host = MEMORY_SPACE_HOST;
        int             err  = c.get_bytes("al_self.u_n", impl.u_n->data(), impl.n_dofs() * sizeof(real_t), impl.u_n->mem_space());
        err                  = err || c.get_bytes("al_self.kind", P->kind->data(), K * sizeof(int), host);
        err                  = err || c.get_bytes("al_self.first", P->first->data(), K * sizeof(idx_t), host);
        err                  = err || c.get_bytes("al_self.second", P->second->data(), K * sizeof(idx_t), host);
        err                  = err || c.get_bytes("al_self.lambda", P->lambda->data(), K * sizeof(real_t), host);
        for (int d = 0; d < 3; ++d) err = err || c.get_bytes("al_self.lambda_t" + std::to_string(d), P->lambda_t->data()[d], K * sizeof(real_t), host);
        err = err || c.get_bytes("al_self.gamma", P->gamma->data(), K * sizeof(real_t), host);
        if (err) return SFEM_FAILURE;
        impl.committed = P->to(impl.es);
        impl.pairs     = impl.committed;
        return SFEM_SUCCESS;
    }

}  // namespace sfem
