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
#include <chrono>
#include <cstdlib>
#include <random>  // DEBUG(hexfine): the Lanczos saddle check's start vector
#include <vector>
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

            host_block_diagonal(y, lin);
            if (!jacobi) {
                no_mask = create_host_buffer<mask_t>(mask_count(3 * nn));
                std::fill(no_mask->data(), no_mask->data() + no_mask->size(), mask_t(0));
                jacobi = h_shiftable_block_sym_jacobi<real_t>(block_diag, no_mask);
                jacobi->set_relaxation_parameter(1);
                cg->set_preconditioner_op(jacobi);
            } else {
                jacobi->set_diag(block_diag);
            }
            if (fused) invert_block_diagonal();
        }

        /// Host: block_diag = the projected function tangent's 3 x 3 diagonal blocks (at y; null: already there)
        /// plus the pairs', the identity on the prescribed dofs. Positive definite: the block Jacobi's matrix.
        void host_block_diagonal(const real_t* const SFEM_RESTRICT y, const ALLinearised& lin) {
            const ptrdiff_t      n   = nn;
            const char* const    fx  = fixed->data();
            const real_t* const  m3  = M3 ? M3->data() : nullptr;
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
                const idx_t k = m3 ? node_pc[a] : idx_t(-1);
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

        /// EXPERIMENT(tr): Newton direction of the shifted system (A + lam diag(A)) p = -g by CHOLMOD's Cholesky.
        /// False if the shifted matrix is not positive definite. The assembled values stay unchanged.
        bool direction_shifted(const real_t lam) {
#ifdef SFEM_ENABLE_CHOLMOD
            const count_t* const rp  = node_rowptr->data();
            const idx_t* const   ci  = node_colidx->data();
            const real_t* const  v   = values->data();
            real_t* const        out = cholmod->values();
#pragma omp parallel for
            for (ptrdiff_t i = 0; i < nn; ++i) {
                const count_t begin = rp[i], ncols = rp[i + 1] - rp[i];
                for (int a = 0; a < 3; ++a) {
                    real_t* const dest = out + 9 * (ptrdiff_t)begin + 3 * (ptrdiff_t)ncols * a;
                    for (count_t k = begin; k < begin + ncols; ++k)
                        for (int b = 0; b < 3; ++b) {
                            real_t w = v[9 * k + 3 * a + b];
                            if (ci[k] == i && a == b) w += lam * std::max(std::abs(w), real_t(1e-300));
                            dest[3 * (k - begin) + b] = w;
                        }
                }
            }
            if (!cholmod->factorise_cholesky()) return false;
            const ptrdiff_t n = n_dofs();
            for (ptrdiff_t i = 0; i < n; ++i) rhs->data()[i] = -g->data()[i];
            cholmod->solve(rhs->data(), p->data());
            return true;
#else
            (void)lam;
            return false;
#endif
        }

        /// EXPERIMENT(tr): trust-region step on the exact tangent (assembled in values): the smallest lam tried with
        /// A + lam diag(A) positive definite and max|p| <= cap (Marquardt), lam by geometric bisection. On return p
        /// holds the step; false if none was found.
        bool tr_step(const real_t cap) {
            const ptrdiff_t n  = n_dofs();
            real_t*         pp = p->data();
            const real_t*   v  = values->data();
            const count_t*  rp = node_rowptr->data();
            const idx_t*    ci = node_colidx->data();
            real_t          lam_g = 0;  // max |g_i / A_ii| / cap: the gradient limit fits the cap
            for (ptrdiff_t i = 0; i < nn; ++i)
                for (count_t k = rp[i]; k < rp[i + 1]; ++k)
                    if (ci[k] == i)
                        for (int a = 0; a < 3; ++a)
                            lam_g = std::max(lam_g, std::abs(g->data()[3 * i + a]) / std::max(std::abs(v[9 * k + 4 * a]), real_t(1e-300)));
            lam_g /= cap;
            std::vector<real_t> best;
            real_t              lo = 0, hi = 0, best_len = 0;
            int                 trials = 0;
            for (real_t lam = std::max(lam_g, real_t(1e-12)); trials < 8; lam *= 4) {  // a fitting lam
                ++trials;
                if (direction_shifted(lam) && max_abs(pp) <= cap) {
                    hi = lam, best_len = max_abs(pp);
                    best.assign(pp, pp + n);
                    break;
                }
                lo = lam;
            }
            if (best.empty()) return false;
            for (int it = 0; it < 5 && best_len < cap / 2; ++it) {  // shorten lam while the step is well inside
                const real_t lam = lo > 0 ? std::sqrt(lo * hi) : hi / 16;
                ++trials;
                if (direction_shifted(lam) && max_abs(pp) <= cap) {
                    hi = lam, best_len = max_abs(pp);
                    best.assign(pp, pp + n);
                } else {
                    lo = lam;
                }
            }
            std::copy(best.begin(), best.end(), pp);
            if (opts.verbose > 1) printf("    trust region: lam %.3e (gradient limit %.3e), max|p| %.3e, %d factorisations\n", hi, lam_g, best_len, trials);
            return true;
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

        // DEBUG(hexfine): saddle check of a converged subproblem, host only ----------------------------------

        /// Smallest eigenvalue of the symmetric tridiagonal (a, b): b[i] couples i and i + 1. Sturm bisection.
        static real_t tridiag_min_eig(const std::vector<real_t>& a, const std::vector<real_t>& b) {
            const int k  = (int)a.size();
            real_t    lo = INFINITY, hi = -INFINITY;
            for (int i = 0; i < k; ++i) {
                const real_t r = (i > 0 ? std::abs(b[i - 1]) : 0) + (i + 1 < k ? std::abs(b[i]) : 0);
                lo = std::min(lo, a[i] - r), hi = std::max(hi, a[i] + r);
            }
            const auto below = [&](const real_t x) {  // eigenvalues < x
                int    c = 0;
                real_t q = 1;
                for (int i = 0; i < k; ++i) {
                    q = a[i] - x - (i > 0 ? b[i - 1] * b[i - 1] / q : 0);
                    if (q == 0) q = -1e-300;
                    c += q < 0;
                }
                return c;
            };
            for (int it = 0; it < 200 && hi - lo > 1e-14 * std::max(std::abs(lo), std::abs(hi)); ++it) {
                const real_t mid = (lo + hi) / 2;
                (below(mid) >= 1 ? hi : lo) = mid;
            }
            return (lo + hi) / 2;
        }

        /// Eigenvector of the tridiagonal for the eigenvalue theta: inverse iteration (Thomas, no pivoting)
        static std::vector<real_t> tridiag_eigvec(const std::vector<real_t>& a, const std::vector<real_t>& b, const real_t theta) {
            const int           k = (int)a.size();
            std::vector<real_t> s(k, 1), c(k), d(k);
            const real_t        shift = theta - 1e-10 * std::max(real_t(1), std::abs(theta));
            for (int rep = 0; rep < 4; ++rep) {
                // forward elimination of (T - shift I) x = s
                real_t den = a[0] - shift;
                c[0]       = k > 1 ? b[0] / den : 0;
                d[0]       = s[0] / den;
                for (int i = 1; i < k; ++i) {
                    den  = a[i] - shift - b[i - 1] * c[i - 1];
                    c[i] = i + 1 < k ? b[i] / den : 0;
                    d[i] = (s[i] - b[i - 1] * d[i - 1]) / den;
                }
                s[k - 1] = d[k - 1];
                for (int i = k - 2; i >= 0; --i) s[i] = d[i] - c[i] * s[i + 1];
                real_t nrm = 0;
                for (const real_t v : s) nrm += v * v;
                nrm = std::sqrt(nrm);
                for (real_t& v : s) v /= nrm;
            }
            return s;
        }

        /// Lanczos on the exact tangent at y (assembled here), preconditioned by the block Jacobi of the projected
        /// one (positive definite, so P^-1 H has H's inertia), from a fixed random start. A negative Ritz value
        /// proves a saddle: its Ritz vector has negative curvature (checked by a product with H). Prints the
        /// result; returns the smallest Ritz value.
        real_t lanczos_check(const ALLinearised& lin, const real_t* const SFEM_RESTRICT y, const int max_it) {
            const ptrdiff_t n  = n_dofs();
            const char*     fx = fixed->data();
            assemble(y, false, lin);
            host_block_diagonal(y, lin);
            // the inverse of each 3 x 3 block
            std::vector<real_t> Pi(9 * (size_t)nn);
            {
                const real_t* const D = block_diag->data();
                for (ptrdiff_t a = 0; a < nn; ++a) {
                    real_t B[9];
                    for (int s = 0; s < 6; ++s) B[3 * SYM[s][0] + SYM[s][1]] = B[3 * SYM[s][1] + SYM[s][0]] = D[6 * a + s];
                    const real_t c00 = B[4] * B[8] - B[5] * B[7], c01 = B[5] * B[6] - B[3] * B[8], c02 = B[3] * B[7] - B[4] * B[6];
                    const real_t det = B[0] * c00 + B[1] * c01 + B[2] * c02;
                    real_t* const o = &Pi[9 * a];
                    o[0] = c00 / det, o[3] = c01 / det, o[6] = c02 / det;
                    o[1] = (B[2] * B[7] - B[1] * B[8]) / det, o[4] = (B[0] * B[8] - B[2] * B[6]) / det, o[7] = (B[1] * B[6] - B[0] * B[7]) / det;
                    o[2] = (B[1] * B[5] - B[2] * B[4]) / det, o[5] = (B[2] * B[3] - B[0] * B[5]) / det, o[8] = (B[0] * B[4] - B[1] * B[3]) / det;
                }
            }
            const auto prec = [&](const real_t* r, real_t* z) {
#pragma omp parallel for
                for (ptrdiff_t a = 0; a < nn; ++a)
                    for (int i = 0; i < 3; ++i) z[3 * a + i] = Pi[9 * a + 3 * i] * r[3 * a] + Pi[9 * a + 3 * i + 1] * r[3 * a + 1] + Pi[9 * a + 3 * i + 2] * r[3 * a + 2];
            };
            const auto Hx = [&](const real_t* x, real_t* out) {
                std::fill(out, out + n, real_t(0));
                A->apply(x, out);
            };
            const auto dotv = [&](const real_t* u, const real_t* v) { return al_dot(n, u, v); };

            std::vector<std::vector<real_t>> Q, U;  // Q^T P Q = I, U = P Q
            std::vector<real_t>              alpha, beta, w(n), z(n), r(n);
            std::mt19937_64                  rng(12345);
            std::uniform_real_distribution<real_t> uni(-1, 1);
            for (ptrdiff_t i = 0; i < n; ++i) r[i] = fx[i] ? 0 : uni(rng);
            prec(r.data(), z.data());
            real_t bt = std::sqrt(dotv(r.data(), z.data()));
            Q.emplace_back(n), U.emplace_back(n);
            for (ptrdiff_t i = 0; i < n; ++i) Q[0][i] = z[i] / bt, U[0][i] = r[i] / bt;

            real_t      theta = INFINITY, res = INFINITY;
            const char* verdict = "inconclusive";
            int         j       = 0;
            for (; j < max_it; ++j) {
                Hx(Q[j].data(), w.data());
                const real_t aj = dotv(Q[j].data(), w.data());
                alpha.push_back(aj);
                for (ptrdiff_t i = 0; i < n; ++i) w[i] -= aj * U[j][i] + (j > 0 ? beta[j - 1] * U[j - 1][i] : 0);
                for (int pass = 0; pass < 2; ++pass)  // full reorthogonalisation in the P inner product
                    for (int l = 0; l <= j; ++l) {
                        const real_t c = dotv(Q[l].data(), w.data());
                        for (ptrdiff_t i = 0; i < n; ++i) w[i] -= c * U[l][i];
                    }
                prec(w.data(), z.data());
                const real_t wz = dotv(w.data(), z.data());
                const real_t bj = wz > 0 ? std::sqrt(wz) : 0;

                theta                     = tridiag_min_eig(alpha, beta);
                const std::vector<real_t> s = tridiag_eigvec(alpha, beta, theta);
                res                       = bj * std::abs(s.back());
                if (theta < 0) {  // a negative Ritz value: its vector has negative curvature (verified below)
                    verdict = "saddle";
                    ++j;
                    break;
                }
                if (theta > 0 && res < 1e-2 * theta) {
                    verdict = "minimum";
                    ++j;
                    break;
                }
                if (!(bj > 1e-14 * std::abs(aj))) {
                    verdict = theta < 0 ? "saddle" : "minimum";  // invariant subspace
                    ++j;
                    break;
                }
                beta.push_back(bj);
                Q.emplace_back(n), U.emplace_back(n);
                for (ptrdiff_t i = 0; i < n; ++i) Q[j + 1][i] = z[i] / bj, U[j + 1][i] = w[i] / bj;
            }
            // the Ritz vector's curvature, by a product with H: the certificate
            const int                 k = (int)alpha.size();
            const std::vector<real_t> s = tridiag_eigvec(alpha, std::vector<real_t>(beta.begin(), beta.begin() + (k - 1)), theta);
            std::vector<real_t>       v(n, 0), pv(n, 0);
            for (int l = 0; l < k; ++l)
                for (ptrdiff_t i = 0; i < n; ++i) v[i] += s[l] * Q[l][i], pv[i] += s[l] * U[l][i];
            Hx(v.data(), w.data());
            const real_t rq = dotv(v.data(), w.data()) / dotv(v.data(), pv.data());
            printf("    lanczos: %d its, smallest Ritz value %.4e (residual %.2e), Rayleigh quotient %.4e: %s\n", j, theta, res, rq, verdict);
#ifdef SFEM_ENABLE_CHOLMOD
            if (!use_cg && cholmod) {  // validation against the factorisation's inertia at the same point
                const int kind = direction(true);
                printf("    inertia at the same point: %s, %td negative pivots\n", kind == 1 ? "Cholesky (positive definite)" : kind == 2 ? "LDL^T" : "failed",
                       kind == 2 ? cholmod->negative_pivots() : ptrdiff_t(0));
            }
#endif
            return theta;
        }

        // DEBUG(hexfine): LOBPCG saddle check (host prototype) -------------------------------------------------

        /// Eigen-decomposition of the small symmetric k x k matrix a (row major, destroyed): ascending values,
        /// vectors as columns of v. Cyclic Jacobi.
        static void small_sym_eig(const int k, std::vector<real_t>& a, std::vector<real_t>& vals, std::vector<real_t>& v) {
            v.assign((size_t)k * k, 0);
            for (int i = 0; i < k; ++i) v[i * k + i] = 1;
            for (int sweep = 0; sweep < 100; ++sweep) {
                real_t off = 0, diag = 0;
                for (int i = 0; i < k; ++i) {
                    diag += a[i * k + i] * a[i * k + i];
                    for (int j = i + 1; j < k; ++j) off += a[i * k + j] * a[i * k + j];
                }
                if (off <= 1e-30 * diag) break;
                for (int p = 0; p < k; ++p)
                    for (int q = p + 1; q < k; ++q) {
                        if (a[p * k + q] == 0) continue;
                        const real_t th = (a[q * k + q] - a[p * k + p]) / (2 * a[p * k + q]);
                        const real_t t  = (th >= 0 ? 1 : -1) / (std::abs(th) + std::sqrt(th * th + 1));
                        const real_t c = 1 / std::sqrt(t * t + 1), sn = t * c;
                        for (int r = 0; r < k; ++r) {  // a = J^T a J
                            const real_t arp = a[r * k + p], arq = a[r * k + q];
                            a[r * k + p] = c * arp - sn * arq, a[r * k + q] = sn * arp + c * arq;
                        }
                        for (int r = 0; r < k; ++r) {
                            const real_t apr = a[p * k + r], aqr = a[q * k + r];
                            a[p * k + r] = c * apr - sn * aqr, a[q * k + r] = sn * apr + c * aqr;
                        }
                        for (int r = 0; r < k; ++r) {
                            const real_t vrp = v[r * k + p], vrq = v[r * k + q];
                            v[r * k + p] = c * vrp - sn * vrq, v[r * k + q] = sn * vrp + c * vrq;
                        }
                    }
            }
            std::vector<int> idx(k);
            for (int i = 0; i < k; ++i) idx[i] = i;
            std::sort(idx.begin(), idx.end(), [&](int x, int z) { return a[x * k + x] < a[z * k + z]; });
            std::vector<real_t> vs((size_t)k * k);
            vals.resize(k);
            for (int c = 0; c < k; ++c) {
                vals[c] = a[idx[c] * k + idx[c]];
                for (int r = 0; r < k; ++r) vs[r * k + c] = v[r * k + idx[c]];
            }
            v.swap(vs);
        }

        std::vector<std::vector<real_t>> lobpcg_warm;  // the last check's Ritz vectors

        /// Block inverse of block_diag (host_block_diagonal), 9 per node
        void block_diagonal_inverse(std::vector<real_t>& Pi) const {
            Pi.resize(9 * (size_t)nn);
            const real_t* const D = block_diag->data();
#pragma omp parallel for
            for (ptrdiff_t a = 0; a < nn; ++a) {
                real_t B[9];
                for (int s = 0; s < 6; ++s) B[3 * SYM[s][0] + SYM[s][1]] = B[3 * SYM[s][1] + SYM[s][0]] = D[6 * a + s];
                const real_t c00 = B[4] * B[8] - B[5] * B[7], c01 = B[5] * B[6] - B[3] * B[8], c02 = B[3] * B[7] - B[4] * B[6];
                const real_t det = B[0] * c00 + B[1] * c01 + B[2] * c02;
                real_t* const o = &Pi[9 * a];
                o[0] = c00 / det, o[3] = c01 / det, o[6] = c02 / det;
                o[1] = (B[2] * B[7] - B[1] * B[8]) / det, o[4] = (B[0] * B[8] - B[2] * B[6]) / det, o[7] = (B[1] * B[6] - B[0] * B[7]) / det;
                o[2] = (B[1] * B[5] - B[2] * B[4]) / det, o[5] = (B[2] * B[3] - B[0] * B[5]) / det, o[8] = (B[0] * B[4] - B[1] * B[3]) / det;
            }
        }

        /// LOBPCG for the smallest eigenvalues of the exact tangent H at y (standard problem, preconditioned by the
        /// block Jacobi of the projected tangent), block size m, warm started from the last check. Every Ritz
        /// value is the Rayleigh quotient of an explicit vector: a negative one proves a saddle. Prints; returns
        /// the smallest Ritz value.
        real_t lobpcg_check(const ALLinearised& lin, const real_t* const SFEM_RESTRICT y, const int max_it, const int m, const bool warm, real_t* const rq_out = nullptr) {
            using V          = std::vector<real_t>;
            const auto      t0 = std::chrono::steady_clock::now();
            const ptrdiff_t n  = n_dofs();
            const char*     fx = fixed->data();
            assemble(y, false, lin);
            host_block_diagonal(y, lin);
            V Pi;
            block_diagonal_inverse(Pi);
            int        matvecs = 0;
            const auto Hx      = [&](const V& x, V& out) {
                out.assign(n, 0);
                A->apply(x.data(), out.data());
                ++matvecs;
            };
            const auto dotv = [&](const V& u, const V& v) { return al_dot(n, u.data(), v.data()); };
            const auto prec = [&](const V& r, V& z) {
                z.resize(n);
#pragma omp parallel for
                for (ptrdiff_t a = 0; a < nn; ++a)
                    for (int i = 0; i < 3; ++i)
                        z[3 * a + i] = fx[3 * a + i] ? 0 : Pi[9 * a + 3 * i] * r[3 * a] + Pi[9 * a + 3 * i + 1] * r[3 * a + 1] + Pi[9 * a + 3 * i + 2] * r[3 * a + 2];
            };
            static std::mt19937_64                 rng(12345);
            std::uniform_real_distribution<real_t> uni(-1, 1);
            const bool                             from_warm = warm && (int)lobpcg_warm.size() == m;

            // basis B (orthonormal) with its images HB; add a vector (with its image, or null: computed)
            std::vector<V> B, HB;
            const auto     add = [&](V v, V* hv) {
                const real_t n0 = std::sqrt(dotv(v, v));
                for (int pass = 0; pass < 2; ++pass)
                    for (size_t j = 0; j < B.size(); ++j) {
                        const real_t c = dotv(B[j], v);
                        for (ptrdiff_t i = 0; i < n; ++i) v[i] -= c * B[j][i];
                        if (hv)
                            for (ptrdiff_t i = 0; i < n; ++i) (*hv)[i] -= c * HB[j][i];
                    }
                const real_t nv = std::sqrt(dotv(v, v));
                if (!(nv > 1e-8 * n0)) return;
                for (ptrdiff_t i = 0; i < n; ++i) v[i] /= nv;
                V h;
                if (hv) {
                    h = *hv;
                    for (ptrdiff_t i = 0; i < n; ++i) h[i] /= nv;
                } else {
                    Hx(v, h);
                }
                B.push_back(std::move(v));
                HB.push_back(std::move(h));
            };

            std::vector<V> X(m), HX(m), P, HP;
            for (int c = 0; c < m; ++c) {
                V v(n);
                if (from_warm) {
                    const real_t nw = std::sqrt(dotv(lobpcg_warm[c], lobpcg_warm[c]) / n);
                    for (ptrdiff_t i = 0; i < n; ++i) v[i] = fx[i] ? 0 : lobpcg_warm[c][i] + 1e-2 * nw * uni(rng);
                } else {
                    for (ptrdiff_t i = 0; i < n; ++i) v[i] = fx[i] ? 0 : uni(rng);
                }
                add(std::move(v), nullptr);
            }
            V           theta, R;
            real_t      res     = INFINITY;
            const char* verdict = "inconclusive";
            int         it      = 0;
            for (;; ++it) {
                // Rayleigh-Ritz on the basis
                const int k = (int)B.size();
                V         As((size_t)k * k), vals, C;
                for (int i = 0; i < k; ++i)
                    for (int j = i; j < k; ++j) As[i * k + j] = As[j * k + i] = (dotv(B[i], HB[j]) + dotv(B[j], HB[i])) / 2;
                small_sym_eig(k, As, vals, C);
                const int mm = std::min(m, k);
                const int nx = (int)X.size() && it > 0 ? (int)X.size() : 0;  // the first nx basis vectors are the old X
                std::vector<V> Xn(mm, V(n, 0)), HXn(mm, V(n, 0)), Pn, HPn;
                for (int c = 0; c < mm; ++c)
                    for (int j = 0; j < k; ++j) {
                        const real_t w = C[j * k + c];
                        for (ptrdiff_t i = 0; i < n; ++i) Xn[c][i] += w * B[j][i], HXn[c][i] += w * HB[j][i];
                    }
                if (it > 0) {
                    Pn.assign(mm, V(n, 0)), HPn.assign(mm, V(n, 0));
                    for (int c = 0; c < mm; ++c)
                        for (int j = nx; j < k; ++j) {
                            const real_t w = C[j * k + c];
                            for (ptrdiff_t i = 0; i < n; ++i) Pn[c][i] += w * B[j][i], HPn[c][i] += w * HB[j][i];
                        }
                }
                X.swap(Xn), HX.swap(HXn), P.swap(Pn), HP.swap(HPn);
                theta.assign(vals.begin(), vals.begin() + mm);

                // residuals and the tests
                std::vector<V> W(mm);
                real_t         worst = 0;
                for (int c = 0; c < mm; ++c) {
                    R.resize(n);
                    for (ptrdiff_t i = 0; i < n; ++i) R[i] = HX[c][i] - theta[c] * X[c][i];
                    const real_t rn = std::sqrt(dotv(R, R));
                    if (c == 0) res = rn;
                    worst = std::max(worst, rn / std::max(std::abs(theta[c]), real_t(1e-300)));
                    prec(R, W[c]);
                }
                if (theta[0] < 0) {
                    verdict = "saddle";
                    break;
                }
                if (worst < 1e-2) {
                    verdict = "minimum";
                    break;
                }
                if (it >= max_it) break;

                // the next basis: X, P (images by recurrence), W (images computed)
                B.clear(), HB.clear();
                for (int c = 0; c < mm; ++c) {
                    B.push_back(X[c]);
                    HB.push_back(HX[c]);
                }
                for (int c = 0; c < (int)P.size(); ++c) add(P[c], &HP[c]);
                // X stays the first block: re-orthonormalise nothing (it is orthonormal from Rayleigh-Ritz)
                for (int c = 0; c < mm; ++c) add(W[c], nullptr);
                X.resize(mm);
            }
            // certificate: the first Ritz vector's curvature by an explicit product
            V hx;
            Hx(X[0], hx);
            const real_t rq = dotv(X[0], hx) / dotv(X[0], X[0]);
            lobpcg_warm     = X;
            if (rq_out) *rq_out = rq;
            const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("    lobpcg: m %d %s, %d its, %d matvecs, smallest Ritz value %.4e (residual %.2e), Rayleigh quotient %.4e: %s (%.3f s)\n", m,
                   from_warm ? "warm" : "cold", it, matvecs, theta[0], res, rq, verdict, secs);
#ifdef SFEM_ENABLE_CHOLMOD
            static const int show_inertia = smesh::Env::read("SFEM_AL_LOBPCG_INERTIA", 1);
            if (show_inertia && !use_cg && cholmod) {
                const int kind = direction(true);
                printf("    inertia at the same point: %s, %td negative pivots\n", kind == 1 ? "Cholesky (positive definite)" : kind == 2 ? "LDL^T" : "failed",
                       kind == 2 ? cholmod->negative_pivots() : ptrdiff_t(0));
            }
#endif
            return theta[0];
        }

        /// DEBUG(hexfine): one step from the saddle y along the last check's negative-curvature vector d
        /// (d^T H d = rq |d|^2 < 0): |d|_inf scaled to newton_cap, pointed downhill (both signs tried when g^T d
        /// is negligible), backtracking until L(y + a d) <= L(y) + a g^T d + a^2 d^T H d / 4. True if taken.
        template <typename Lagrangian>
        bool escape_step(real_t* const SFEM_RESTRICT y, const real_t rq, const Lagrangian& L, real_t* const E0) {
            const ptrdiff_t n  = n_dofs();
            real_t* const   xs = xtrial->data();
            std::vector<real_t> d = lobpcg_warm[0];
            real_t          dm = 0;
            for (const real_t v : d) dm = std::max(dm, std::abs(v));
            if (!(dm > 0)) return false;
            for (real_t& v : d) v *= newton_cap / dm;
            const real_t dd   = al_dot(n, d.data(), d.data());
            const real_t curv = rq * dd;  // d^T H d
            real_t       gd   = al_dot(n, g->data(), d.data());
            const bool   both = std::abs(gd) < 1e-8 * std::sqrt(al_dot(n, g->data(), g->data()) * dd) + 1e-300;
            if (gd > 0) {
                for (real_t& v : d) v = -v;
                gd = -gd;
            }
            for (real_t r = 1; r >= real_t(1) / 64; r /= 2) {
                real_t best = INFINITY;
                int    sign = 0;
                for (const int sg : {1, -1}) {
                    if (sg < 0 && !both) break;
                    for (ptrdiff_t i = 0; i < n; ++i) xs[i] = y[i] + sg * r * d[i];
                    const real_t E1 = L(xs);
                    if (E1 < best) best = E1, sign = sg;
                }
                if (best <= *E0 + r * gd + r * r * curv / 4) {  // the curvature must pay: contact can block d
                    for (ptrdiff_t i = 0; i < n; ++i) y[i] += sign * r * d[i];
                    printf("    escape: |step|_inf %.3e (r %.4g, sign %d), E %.10e -> %.10e, predicted curvature term %.3e\n", r * newton_cap, r, sign, *E0, best,
                           r * r * curv / 2);
                    *E0 = best;
                    return true;
                }
            }
            printf("    escape: no decrease along the negative-curvature vector\n");
            return false;
        }

        /// DEBUG(hexfine): the saddle check once per time step, at the converged state x (linearised there): on a
        /// verified saddle, y (= x on entry) is moved past it and true is returned (the step goes on from y).
        bool step_saddle_escape(const ALLinearised& lin, const real_t* const x, real_t* const SFEM_RESTRICT y, const real_t mu) {
            static const int its    = smesh::Env::read("SFEM_AL_LOBPCG", 0);
            static const int m      = smesh::Env::read("SFEM_AL_LOBPCG_M", 1);
            static const int warm   = smesh::Env::read("SFEM_AL_LOBPCG_WARM", 1);
            static const int escape = smesh::Env::read("SFEM_AL_ESCAPE", 0);
            if (its <= 0 || dev) return false;
            gradient(lin, x, y, mu, false, true);
            real_t       rq    = 0;
            const real_t theta = lobpcg_check(lin, y, its, m, warm != 0, &rq);
            if (!(escape && theta < 0 && rq < 0)) return false;
            const auto L  = [&](const real_t* const z) { return bulk_value(z) + contact_energy(lin, mu, x, z); };
            real_t     E0 = L(y);
            if (escape_step(y, rq, L, &E0)) return true;
            // refused: the energy along +-d (|d|_inf = newton_cap), split into bulk and contact
            const ptrdiff_t     n = n_dofs();
            std::vector<real_t> d = lobpcg_warm[0], z(n);
            real_t              dm = 0;
            for (const real_t v : d) dm = std::max(dm, std::abs(v));
            for (real_t& v : d) v *= newton_cap / dm;
            const real_t dd = al_dot(n, d.data(), d.data()), gd = al_dot(n, g->data(), d.data());
            const real_t B0 = bulk_value(y), C0 = contact_energy(lin, mu, x, y);
            printf("    refused escape: pairs %ld mu %.2e |d|_inf %.2e g.d %.2e, d^T H d %.2e\n", (long)lin.size, mu, newton_cap, gd, rq * dd);
            for (real_t r = 4; r >= real_t(1) / 4096; r /= 4) {
                real_t db[2], dc[2];
                for (int k = 0; k < 2; ++k) {
                    const real_t sg = k ? -1 : 1;
                    for (ptrdiff_t i = 0; i < n; ++i) z[i] = y[i] + sg * r * d[i];
                    db[k] = bulk_value(z.data()) - B0, dc[k] = contact_energy(lin, mu, x, z.data()) - C0;
                }
                printf("      r %8.2e: +d bulk %+.3e contact %+.3e | -d bulk %+.3e contact %+.3e | model %+.3e\n", r, db[0], dc[0], db[1], dc[1],
                       r * r * rq * dd / 2);
            }
            return false;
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
            int  escapes    = 0;  // DEBUG(hexfine): saddle escapes in this solve

            for (int it = 0; it < opts.max_newton; ++it) {
                *gnorm = gradient(lin, x0, y, mu, !exact, true);
                if (*gnorm <= opts.tol) {
                    static const int lanczos_its = smesh::Env::read("SFEM_AL_LANCZOS", 0);  // DEBUG(hexfine)
                    if (exact && lanczos_its > 0 && !dev) lanczos_check(lin, y, lanczos_its);
                    static const int lobpcg_its  = smesh::Env::read("SFEM_AL_LOBPCG", 0);  // DEBUG(hexfine)
                    static const int lobpcg_m    = smesh::Env::read("SFEM_AL_LOBPCG_M", 1);
                    static const int lobpcg_warm_on = smesh::Env::read("SFEM_AL_LOBPCG_WARM", 1);
                    static const int escape_on = smesh::Env::read("SFEM_AL_ESCAPE", 0);
                    static const int at_step   = smesh::Env::read("SFEM_AL_LOBPCG_STEP", 0);
                    if (exact && lobpcg_its > 0 && !dev && !at_step) {
                        real_t       rq    = 0;
                        const real_t theta = lobpcg_check(lin, y, lobpcg_its, lobpcg_m, lobpcg_warm_on != 0, &rq);
                        if (escape_on && theta < 0 && rq < 0 && escapes < 4 && escape_step(y, rq, L, &E0)) {
                            ++escapes;
                            continue;  // Newton again from the point past the saddle
                        }
                    }
                    return it;
                }

                bool jacobi_ready = false;
                if (use_cg && !projected) {
                    block_jacobi(y, lin);
                    jacobi_ready = true;
                }

                bool      ok       = false;
                bool      tr_used  = false;  // EXPERIMENT(tr)
                real_t    slope    = INFINITY;
                int       dbg_kind = -1;  // DEBUG(hexfine): the exact tangent's factorisation and its inertia
                ptrdiff_t dbg_neg  = -1;
                if (!projected) {
                    assemble(y, false, lin);
                    const int kind = direction(true);
                    dbg_kind       = kind;
#ifdef SFEM_ENABLE_CHOLMOD
                    if (kind == 2 && cholmod) dbg_neg = cholmod->negative_pivots();
#endif
                    if (kind) {
                        slope = dot(g->data(), pp);
                        // A descending step with positive curvature that is too long is shortened to newton_cap
                        // (EXPERIMENT(mode2), SFEM_AL_EXACT_CLIP) instead of giving up the exact tangent
                        static const int clip = smesh::Env::read("SFEM_AL_EXACT_CLIP", 0);
                        if (clip && std::isfinite(slope) && slope < 0) {
                            const real_t mp = max_abs(pp);
                            if (mp > newton_cap && (kind == 1 || curvature() > 0)) {
                                const real_t w = newton_cap / mp;
                                if (dev) {
                                    blas->scal(n_dofs(), w, pp);
                                } else {
                                    for (ptrdiff_t i = 0; i < n_dofs(); ++i) pp[i] *= w;
                                }
                                slope *= w;
                                if (opts.verbose > 1) printf("    exact shortened: max|p| %.3e -> %.3e\n", mp, newton_cap);
                            }
                        }
                        // Only a local, descending step with positive curvature along it: an indefinite tangent can
                        // descend far through parts of the surface outside the active set
                        ok = std::isfinite(slope) && slope < 0 && max_abs(pp) <= real_t(1.000001) * newton_cap;
                        if (ok && kind == 2) ok = curvature() > 0;
                        if (!ok && opts.verbose > 1) {  // DEBUG(hexfine): why the exact tangent's step is refused
                            const real_t mp = max_abs(pp);
                            printf("    exact refused: kind %s slope %.3e max|p| %.3e cap %.3e%s\n", kind == 2 ? "ldlt" : "chol", slope, mp, newton_cap,
                                   (std::isfinite(slope) && slope < 0 && mp <= newton_cap && kind == 2) ? " curvature<=0" : "");
                        }
                    } else if (opts.verbose > 1) {
                        printf("    exact refused: factorisation failed (Cholesky and LDL^T)\n");  // DEBUG(hexfine)
                    }
                    static const int tr = smesh::Env::read("SFEM_AL_TR", 0);  // EXPERIMENT(tr)
                    static const real_t tr_scale = smesh::Env::read("SFEM_AL_TR_CAP", real_t(1));  // radius / newton_cap
                    if (!ok && tr && !use_cg && cholmod && tr_step(tr_scale * newton_cap)) {
                        slope = dot(g->data(), pp);
                        ok    = std::isfinite(slope) && slope < 0;
                        if (ok) tr_used = true;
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
                    printf("    newton %2d E0 %.10e |g| %.6e %s slope %.6e max|p| %.3e r %.4g E1 %.10e tangent %s neg %td\n", it, E0, *gnorm, ok ? "exact" : "proj ", slope,
                           max_abs(pp), r, E1, dbg_kind < 0 ? "-" : dbg_kind == 0 ? "fail" : dbg_kind == 1 ? "chol" : "ldlt", dbg_neg);
                }

                if (ok && r < real_t(1) / 64 && !tr_used) {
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

    // DEBUG(hexfine) -------------------------------------------------------------------------------------------
    // Per-outer-iteration record and state snapshots of the AL loop, under SFEM_AL_DEBUG_DIR (host runs only)
    static const char* al_debug_dir() {
        static const char* d = std::getenv("SFEM_AL_DEBUG_DIR");
        return d;
    }
    static int    g_dbg_solve = 0;
    static double g_dbg_t = 0, g_dbg_dt = 0;
    static FILE*  g_dbg_csv = nullptr;

    // DEBUG(drift): the 16 pairs with the largest |lambda change| of an outer iteration, to <dir>/drift.csv
    static void al_debug_drift(const ALLinearised&         lin,
                               const real_t* const         lam_old,
                               const real_t* const         x,
                               const real_t* const         xn,
                               const real_t* const         y,
                               const ALPairs&              pairs,
                               const int* const            active,
                               const real_t                delta,
                               const real_t                mu,
                               const int                   k) {
        static FILE* f = nullptr;
        if (!f) {
            f = fopen((std::string(al_debug_dir()) + "/drift.csv").c_str(), "w");
            fprintf(f, "solve,t,k,mu,rank,kind,first,second,active,gamma,lam_old,lam_new,c,dist0,nx,ny,nz");
            for (int j = 0; j < 8; ++j) fprintf(f, ",v%d", j);
            for (int j = 0; j < 8; ++j) fprintf(f, ",w%d", j);
            fprintf(f, "\n");
        }
        const ALLinView v = al_view(lin);
        std::vector<ptrdiff_t> idx(lin.size);
        for (ptrdiff_t i = 0; i < lin.size; ++i) idx[i] = i;
        const ptrdiff_t top = std::min<ptrdiff_t>(16, lin.size);
        std::partial_sort(idx.begin(), idx.begin() + top, idx.end(), [&](const ptrdiff_t a, const ptrdiff_t b) {
            return std::fabs(v.lambda[a] - lam_old[a]) > std::fabs(v.lambda[b] - lam_old[b]);
        });
        const ALPairsView pv = al_view(pairs);
        for (ptrdiff_t r = 0; r < top; ++r) {
            const ptrdiff_t i = idx[r];
            real_t          c, s1, s2;
            al_gap_and_slip(v, i, x, xn, y, &c, &s1, &s2);
            fprintf(f, "%d,%.10g,%d,%.6g,%ld,%d,%ld,%ld,%d,%.4g,%.6e,%.6e,%.6e,%.6e,%.6f,%.6f,%.6f", g_dbg_solve, g_dbg_t, k, (double)mu, (long)r, pv.kind[i],
                    (long)pv.first[i], (long)pv.second[i], active[i], (double)pv.gamma[i], (double)lam_old[i], (double)v.lambda[i], (double)c,
                    (double)(v.c0[i] + delta), (double)v.frame[0][i], (double)v.frame[1][i], (double)v.frame[2][i]);
            for (int j = 0; j < 8; ++j) fprintf(f, ",%ld", j < v.npp ? (long)v.nodes[j][i] : -1L);
            for (int j = 0; j < 8; ++j) fprintf(f, ",%.4f", j < v.npp ? (double)v.w[j][i] : 0.0);
            fprintf(f, "\n");
        }
        fflush(f);
    }

    struct ALDebugIter {
        bool              on{false};
        real_t            alpha_ccd{1};
        int               halvings{0};
        ptrdiff_t         n_impacts{0}, n_le1{0}, n_le1_in{0};
        real_t            toi{INFINITY};
        int               kind{-1};
        bool              in_set{false};
        std::vector<real_t> x_before;
        std::vector<char>   in_set_flags;
    };

    static void al_debug_write(const std::string& path, const void* data, const size_t bytes) {
        FILE* f = fopen(path.c_str(), "wb");
        if (!f) return;
        if (bytes) fwrite(data, 1, bytes, f);
        fclose(f);
    }

    template <class I>
    static void al_debug_dets(const I& impl, const real_t* const u, real_t* cmin, long* cinv, real_t* gmin, long* ginv) {
        *cmin = INFINITY, *gmin = INFINITY, *cinv = 0, *ginv = 0;
        if (impl.element_type != smesh::HEX8) return;
        const idx_t* const* el = impl.elements_host->data();
        const real_t*       XX = impl.X_host->data();
        for (ptrdiff_t e = 0; e < impl.ne; ++e) {
            const real_t c = al_det_hex8(e, el, XX, u), g = al_det_hex8_gauss(e, el, XX, u);
            *cmin = std::min(*cmin, c);
            *gmin = std::min(*gmin, g);
            *cinv += !(c > 0);
            *ginv += !(g > 0);
        }
    }

    template <class I>
    static void al_debug_mesh(const I& impl) {
        const std::string d = al_debug_dir();
        al_debug_write(d + "/mesh_X.f64", impl.X_host->data(), sizeof(real_t) * 3 * impl.nn);
        std::vector<int64_t> el(8 * impl.ne);
        for (ptrdiff_t e = 0; e < impl.ne; ++e)
            for (int k = 0; k < 8; ++k) el[8 * e + k] = impl.elements_host->data()[k][e];
        al_debug_write(d + "/mesh_elements.i64", el.data(), sizeof(int64_t) * el.size());
        const int       fn = (int)impl.faces->extent(0);
        const ptrdiff_t nf = (ptrdiff_t)impl.faces->extent(1);
        std::vector<int64_t> fc(fn * nf);
        for (ptrdiff_t f = 0; f < nf; ++f)
            for (int k = 0; k < fn; ++k) fc[fn * f + k] = impl.surface_to_body->data()[impl.faces->data()[k][f]];
        al_debug_write(d + "/mesh_faces.i64", fc.data(), sizeof(int64_t) * fc.size());
    }

    template <class I, class L>
    static void al_debug_row(const I& impl, const ALDebugIter& g, const int it, const bool exact, const int nit, const real_t gn, const L& lin,
                             const ptrdiff_t n_active, const int added, const real_t alpha, const real_t beta, const real_t dlam, const real_t cmin,
                             const real_t mu, const real_t caught, const real_t* const xh) {
        if (!g_dbg_csv) {
            g_dbg_csv = fopen((std::string(al_debug_dir()) + "/outer.csv").c_str(), "w");
            fprintf(g_dbg_csv,
                    "solve,t,dt,k,exact,newton,gnorm,pairs,active,added,alpha_ccd,halvings,alpha,n_impacts,n_le1,n_le1_in_set,toi_min,toi_kind,"
                    "toi_in_set,beta,dlam_rel,min_c,mu,caught,xh_corner_min,xh_corner_inv,xh_gauss_min,xh_gauss_inv,x_corner_min,x_gauss_min,dist_min\n");
        }
        real_t hc, hg, xc, xg;
        long   hci, hgi, xci, xgi;
        al_debug_dets(impl, xh, &hc, &hci, &hg, &hgi);
        al_debug_dets(impl, g.x_before.data(), &xc, &xci, &xg, &xgi);
        real_t dist = NAN;  // the pairs' smallest distance at the linearisation point (c0 + delta)
        for (ptrdiff_t i = 0; i < lin.size; ++i) dist = std::isnan(dist) ? lin.c0->data()[i] : std::min(dist, lin.c0->data()[i]);
        if (!std::isnan(dist)) dist += impl.opts.delta;
        fprintf(g_dbg_csv, "%d,%.10g,%.6g,%d,%d,%d,%.4e,%ld,%ld,%d,%.6e,%d,%.6e,%ld,%ld,%ld,%.6e,%d,%d,%.4e,%.4e,%.4e,%.4e,%.4e,%.5e,%ld,%.5e,%ld,%.5e,%.5e,%.5e\n",
                g_dbg_solve, g_dbg_t, g_dbg_dt, it, (int)exact, nit, (double)gn, (long)lin.size, (long)n_active, added, (double)g.alpha_ccd, g.halvings,
                (double)alpha, (long)g.n_impacts, (long)g.n_le1, (long)g.n_le1_in, std::isfinite(g.toi) ? (double)g.toi : 9.0, g.kind, (int)g.in_set,
                (double)beta, (double)dlam, (double)cmin, (double)mu, (double)caught, (double)hc, hci, (double)hg, hgi, (double)xc, (double)xg, (double)dist);
        fflush(g_dbg_csv);
    }

    template <class I, class L>
    static void al_debug_snapshot(const I& impl, const ALDebugIter& g, const int it, const L& lin, const int* const active, const real_t* const xh,
                                  const real_t alpha, const ptrdiff_t n_impacts, const SharedBuffer<int>& kind, const SharedBuffer<idx_t>& first,
                                  const SharedBuffer<idx_t>& second, const SharedBuffer<real_t>& toi) {
        char name[256];
        snprintf(name, sizeof(name), "%s/snap_s%04d_k%03d", al_debug_dir(), g_dbg_solve, it);
        const std::string d = name;
        if (system(("mkdir -p '" + d + "'").c_str()) != 0) return;
        const ptrdiff_t n = 3 * impl.nn;
        al_debug_write(d + "/x.f64", g.x_before.data(), sizeof(real_t) * n);
        al_debug_write(d + "/xh.f64", xh, sizeof(real_t) * n);
        const int       npp = lin.nodes_per_pair;
        const ptrdiff_t m   = lin.size;
        std::vector<int64_t> nodes(npp * m), act(m);
        std::vector<double>  w(npp * m), c0(m), lam(m), nrm(3 * m);
        for (ptrdiff_t q = 0; q < m; ++q) {
            for (int a = 0; a < npp; ++a) {
                nodes[npp * q + a] = lin.nodes->data()[a][q];
                w[npp * q + a]     = lin.w->data()[a][q];
            }
            c0[q]  = lin.c0->data()[q];
            lam[q] = lin.lambda->data()[q];
            act[q] = active[q];
            for (int dd = 0; dd < 3; ++dd) nrm[3 * q + dd] = lin.frame->data()[dd][q];
        }
        al_debug_write(d + "/pair_nodes.i64", nodes.data(), 8 * nodes.size());
        al_debug_write(d + "/pair_w.f64", w.data(), 8 * w.size());
        al_debug_write(d + "/pair_c0.f64", c0.data(), 8 * c0.size());
        al_debug_write(d + "/pair_lambda.f64", lam.data(), 8 * lam.size());
        al_debug_write(d + "/pair_active.i64", act.data(), 8 * act.size());
        al_debug_write(d + "/pair_normal.f64", nrm.data(), 8 * nrm.size());
        const int            spp = impl.sv.nodes_per_pair();
        std::vector<int64_t> ik(n_impacts), inodes(spp * n_impacts), ins(n_impacts);
        std::vector<double>  it_(n_impacts);
        for (ptrdiff_t c = 0; c < n_impacts; ++c) {
            ik[c]  = kind->data()[c];
            it_[c] = toi->data()[c];
            ins[c] = g.in_set_flags[c];
            idx_t v[AL_MAX_PAIR_NODES];
            al_pair_nodes(impl.sv, kind->data()[c], first->data()[c], second->data()[c], v);
            for (int a = 0; a < spp; ++a) inodes[spp * c + a] = v[a];
        }
        al_debug_write(d + "/impact_kind.i64", ik.data(), 8 * ik.size());
        al_debug_write(d + "/impact_toi.f64", it_.data(), 8 * it_.size());
        al_debug_write(d + "/impact_in_set.i64", ins.data(), 8 * ins.size());
        al_debug_write(d + "/impact_nodes.i64", inodes.data(), 8 * inodes.size());
        FILE* f = fopen((d + "/meta.txt").c_str(), "w");
        fprintf(f, "solve %d\nt %.10g\ndt %.6g\nk %d\nnpp %d\npairs %ld\nimpacts %ld\nalpha %.6e\nalpha_ccd %.6e\nhalvings %d\n", g_dbg_solve, g_dbg_t, g_dbg_dt, it, npp,
                (long)m, (long)n_impacts, (double)alpha, (double)g.alpha_ccd, g.halvings);
        fclose(f);
    }
    // ----------------------------------------------------------------------------------------- DEBUG(hexfine)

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
            // Positively oriented: the trilinear map's Jacobian at the corners and the centre
            const idx_t* const* const ev = impl.elements_host->data();
            const real_t* const       XX = impl.X->data();
            for (ptrdiff_t e = 0; e < ne; ++e) {
                real_t xe[8][3];
                for (int k = 0; k < 8; ++k)
                    for (int d = 0; d < 3; ++d) xe[k][d] = XX[3 * ev[k][e] + d];
                for (int at = 0; at < 9; ++at) {
                    if (!(al_hex8_det_jacobian(xe, at) > 0)) {
                        fprintf(stderr, "ALSelfContactSolver: element %ld is not positively oriented\n", (long)e);
                        return nullptr;
                    }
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
        if (al_debug_dir()) {  // DEBUG(hexfine)
            if (g_dbg_solve == 0) al_debug_mesh(impl);
            ++g_dbg_solve;
            g_dbg_t  = context.t;
            g_dbg_dt = context.dt;
        }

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
        int                step_escapes = 0;  // DEBUG(hexfine)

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
                // DEBUG(drift): from outer iteration SFEM_AL_DRIFT_FROM on, the pairs with the largest multiplier change
                static const int drift_from = [] {
                    const char* e = std::getenv("SFEM_AL_DRIFT_FROM");
                    return e ? std::atoi(e) : 250;
                }();
                const bool          drift = al_debug_dir() && k >= drift_from;
                std::vector<real_t> lam_old;
                if (drift) lam_old.assign(lin.lambda->data(), lin.lambda->data() + lin.size);
                al_update_multipliers(lin, mu, params.friction, x, xn, xh, &dn, &dtn, impl.active->data());
                if (drift) al_debug_drift(lin, lam_old.data(), x, xn, xh, *impl.pairs, impl.active->data(), params.delta, mu, k);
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
            const real_t alpha_ccd = alpha;  // DEBUG(hexfine)
            int          halvings  = 0;      // DEBUG(hexfine)
            while (alpha > 0) {
                impl.blend(x, alpha, xh, xa);
                if (impl.min_det_jacobian(xa) > 0) break;
                alpha /= 2;
                ++halvings;  // DEBUG(hexfine)
            }
            // DEBUG(hexfine): the impacts that limit alpha, before the active set takes them
            ALDebugIter dbg;
            if (al_debug_dir() && !impl.dev) {
                dbg.on        = true;
                dbg.alpha_ccd = alpha_ccd;
                dbg.halvings  = halvings;
                dbg.n_impacts = n_impacts;
                const ALPairsView pv = al_view(*impl.pairs);
                for (ptrdiff_t c = 0; c < n_impacts; ++c) {
                    const real_t t   = c_toi->data()[c];
                    const bool   ins = al_pairs_contain(pv, c_kind->data()[c], c_first->data()[c], c_second->data()[c]);
                    if (t <= 1) {
                        dbg.n_le1++;
                        dbg.n_le1_in += ins;
                    }
                    if (t < dbg.toi) {
                        dbg.toi   = t;
                        dbg.kind  = c_kind->data()[c];
                        dbg.in_set = ins;
                    }
                }
                dbg.x_before.assign(x, x + n);
                dbg.in_set_flags.resize(n_impacts);
                for (ptrdiff_t c = 0; c < n_impacts; ++c)
                    dbg.in_set_flags[c] = al_pairs_contain(pv, c_kind->data()[c], c_first->data()[c], c_second->data()[c]);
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

            if (dbg.on) {  // DEBUG(hexfine)
                const int it = k + 1;
                al_debug_row(impl, dbg, it, exact, nit, gn, lin, n_active, added, alpha, beta, dn / ref, cmin, mu, caught, xh);
                static const int snaps[] = {1, 2, 3, 5, 10, 20, 50, 100, 101, 102, 103, 104, 200, 201, 297, 298, 299, 300};
                for (int sk : snaps)
                    if (sk == it) al_debug_snapshot(impl, dbg, it, lin, impl.active->data(), xh, alpha, n_impacts, c_kind, c_first, c_second, c_toi);
            }

            if (beta < params.eps && (!params.converge || settled)) {
                static const int at_step = smesh::Env::read("SFEM_AL_LOBPCG_STEP", 0);  // DEBUG(hexfine)
                if (at_step && params.converge && !impl.dev && step_escapes < 4) {
                    auto lin2 = impl.linearise(x);
                    impl.build_pattern(lin2);
                    impl.copy(x, xh);
                    if (impl.step_saddle_escape(lin2, x, xh, mu)) {
                        ++step_escapes;
                        continue;  // the outer loop goes on from past the saddle
                    }
                }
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

    real_t ALSelfContactSolver::max_log_det_change(const real_t* const u_a, const real_t* const u_b) const {
        const auto& impl = *impl_;
        if (impl.dev) return -1;
        const idx_t* const* const el = impl.elements_host->data();
        const real_t* const       X  = impl.X_host->data();
        real_t                    m  = 0;
        if (impl.element_type == smesh::HEX8) {
#pragma omp parallel for reduction(max : m)
            for (ptrdiff_t e = 0; e < impl.ne; ++e) m = std::max(m, al_log_det_change_hex8(e, el, X, u_a, u_b));
        } else {
            const real_t* const Di = impl.Dinv_host->data();
#pragma omp parallel for reduction(max : m)
            for (ptrdiff_t e = 0; e < impl.ne; ++e) m = std::max(m, al_log_det_change_tet4(e, el, Di, X, u_a, u_b));
        }
        return m;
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
