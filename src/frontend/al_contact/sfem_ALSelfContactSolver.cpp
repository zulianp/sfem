#include "sfem_ALSelfContactSolver.hpp"

#include "sfem_BSR.hpp"
#include "sfem_Checkpoint.hpp"
#include "sfem_Function.hpp"
#include "sfem_FunctionSpace.hpp"
#include "sfem_QuantBSRStore.hpp"
#include "sfem_ShiftableJacobi.hpp"
#include "sfem_TeamOperator.hpp"
#include "sfem_TeamReduction.hpp"
#include "sfem_TimeScheme.hpp"
#include "sfem_ALPairOps.hpp"
#include "sfem_cg.hpp"
#include "sfem_mask.hpp"

#include "ops/generated/owner_computes.hpp"
#include "smesh_graph.hpp"
#include "smesh_mesh.hpp"

#include "integrations/smesh/sccd_smesh_ccd.hpp"

#ifdef SFEM_ENABLE_CHOLMOD
#include "sfem_CholmodSolver.hpp"
#endif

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
        SharedBuffer<real_t>                             block_diag;  // 6 per node
        SharedBuffer<mask_t>                             no_mask;
        long                                             linear_its{0};

        // Work vectors (3 x nn unless stated)
        SharedBuffer<real_t> M3;  // 9 per pair
        SharedBuffer<real_t> F;   // 3 per pair: the pairs' forces
        SharedBuffer<real_t> g, p, rhs, xtrial, xh, xa, d, d_prev, Ap, pos;
        SharedBuffer<int>    active;

        ptrdiff_t n_dofs() const { return 3 * nn; }

        // ------------------------------------------------------------------------------------ body

        /// The function's energy at y, +inf where it is not finite (an inverted element)
        real_t bulk_value(const real_t* const SFEM_RESTRICT y) const {
            real_t v = 0;
            if (f->energy_merit(y, &v) != SFEM_SUCCESS || !std::isfinite(v)) return INFINITY;
            return v;
        }

        real_t min_det_jacobian(const real_t* const SFEM_RESTRICT u, ptrdiff_t* const n_inverted = nullptr) const {
            if (element_type == smesh::HEX8) return al_min_det_jacobian_hex8(ne, elements->data(), X->data(), u, n_inverted);
            return al_min_det_jacobian_tet4(ne, elements->data(), Dinv->data(), X->data(), u, n_inverted);
        }

        // ------------------------------------------------------------------------------------ pairs

        /// Index of the pair in the active set, -1 if absent
        ptrdiff_t find(const int kind, const idx_t first, const idx_t second) const {
            const int* const   k  = pairs->kind->data();
            const idx_t* const fi = pairs->first->data();
            const idx_t* const s  = pairs->second->data();
            ptrdiff_t          lo = 0, hi = pairs->size;
            while (lo < hi) {
                const ptrdiff_t mid = (lo + hi) / 2;
                if (al_key_less(k[mid], fi[mid], s[mid], kind, first, second)) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            return lo < pairs->size && k[lo] == kind && fi[lo] == first && s[lo] == second ? lo : -1;
        }

        ALLinearised linearise(const real_t* const x) const {
            SFEM_TRACE_SCOPE("ALSelfContactSolver::linearise");
            auto lin = ALLinearised::create(pairs->size, sv.nodes_per_pair());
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

            const ptrdiff_t     ns  = surface->n_nodes();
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

            SharedBuffer<idx_t>  v_overlap, f_overlap, e0_overlap, e1_overlap;
            SharedBuffer<real_t> vf_tois, ee_tois;
            ccd->find_impact_times(p0, p1, v_overlap, f_overlap, vf_tois, e0_overlap, e1_overlap, ee_tois, opts.ccd_max_depth, opts.ccd_tol);

            const ptrdiff_t n_vf = v_overlap ? (ptrdiff_t)v_overlap->size() : 0;
            const ptrdiff_t n_ee = e0_overlap ? (ptrdiff_t)e0_overlap->size() : 0;
            const ptrdiff_t cap  = std::max<ptrdiff_t>(n_vf + n_ee, 1);

            kind   = create_host_buffer<int>(cap);
            first  = create_host_buffer<idx_t>(cap);
            second = create_host_buffer<idx_t>(cap);
            toi    = create_host_buffer<real_t>(cap);

            const idx_t* const* const fv = faces->data();
            const idx_t* const* const ev = edges->data();

            ptrdiff_t n = 0;
            for (ptrdiff_t i = 0; i < n_vf; ++i) {
                const real_t t = vf_tois->data()[i];
                if (!(t < 1)) continue;
                const idx_t v  = v_overlap->data()[i];
                const idx_t fc = f_overlap->data()[i];
                bool        on = false;
                for (int j = 0; j < sv.face_nodes; ++j) on = on || v == fv[j][fc];
                if (on) continue;
                kind->data()[n]   = ALPairs::VERTEX_FACE;
                first->data()[n]  = v;
                second->data()[n] = fc;
                toi->data()[n]    = t;
                n++;
            }

            for (ptrdiff_t i = 0; i < n_ee; ++i) {
                const real_t t = ee_tois->data()[i];
                if (!(t < 1)) continue;
                const idx_t a = e0_overlap->data()[i];
                const idx_t b = e1_overlap->data()[i];
                if (ev[0][a] == ev[0][b] || ev[0][a] == ev[1][b] || ev[1][a] == ev[0][b] || ev[1][a] == ev[1][b]) continue;
                kind->data()[n]   = ALPairs::EDGE_EDGE;
                first->data()[n]  = std::min(a, b);
                second->data()[n] = std::max(a, b);
                toi->data()[n]    = t;
                n++;
            }

            return n;
        }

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

            real_t* const vt = vertex_toi->data();
            std::fill(vt, vt + surface->n_nodes(), vertex_cap);

            const ptrdiff_t cap   = std::max<ptrdiff_t>(n, 1);
            auto            fresh = create_host_buffer<int>(cap);
            for (ptrdiff_t c = 0; c < n; ++c) {
                const ptrdiff_t at = find(kind->data()[c], first->data()[c], second->data()[c]);
                fresh->data()[c]   = at < 0;
                if (!fresh->data()[c]) {
                    // Colliding again: full weight, so that the merge keeps it (lambda kept)
                    pairs->gamma->data()[at] = 1;
                    continue;
                }
                idx_t v[AL_MAX_PAIR_NODES];
                al_pair_vertices(sv, kind->data()[c], first->data()[c], second->data()[c], v);
                for (int j = 0; j < sv.nodes_per_pair(); ++j) vt[v[j]] = std::min(vt[v[j]], toi->data()[c]);
            }

            auto      taken   = create_host_buffer<idx_t>(cap);
            ptrdiff_t n_taken = 0;
            for (ptrdiff_t c = 0; c < n; ++c) {
                if (!fresh->data()[c]) continue;
                idx_t v[AL_MAX_PAIR_NODES];
                al_pair_vertices(sv, kind->data()[c], first->data()[c], second->data()[c], v);
                bool earliest = opts.all_impacts;
                for (int j = 0; j < sv.nodes_per_pair(); ++j) earliest = earliest || toi->data()[c] <= vt[v[j]];
                if (earliest) taken->data()[n_taken++] = (idx_t)c;
            }

            const int* const   ck = kind->data();
            const idx_t* const cf = first->data();
            const idx_t* const cs = second->data();
            idx_t* const       tk = taken->data();
            std::sort(tk, tk + n_taken, [&](const idx_t a, const idx_t b) { return al_key_less(ck[a], cf[a], cs[a], ck[b], cf[b], cs[b]); });
            n_taken = std::unique(tk, tk + n_taken, [&](const idx_t a, const idx_t b) { return ck[a] == ck[b] && cf[a] == cf[b] && cs[a] == cs[b]; }) - tk;

            const ALPairs& old  = *pairs;
            ptrdiff_t      kept = 0;
            for (ptrdiff_t i = 0; i < old.size; ++i) kept += old.gamma->data()[i] >= real_t(0.01);

            auto      merged = ALPairs::create(kept + n_taken);
            ptrdiff_t i = 0, j = 0, m = 0;
            while (i < old.size || j < n_taken) {
                if (i < old.size && !(old.gamma->data()[i] >= real_t(0.01))) {
                    i++;
                    continue;
                }
                const bool take_old =
                        j >= n_taken ||
                        (i < old.size && al_key_less(old.kind->data()[i], old.first->data()[i], old.second->data()[i], ck[tk[j]], cf[tk[j]], cs[tk[j]]));
                if (take_old) {
                    merged->kind->data()[m]   = old.kind->data()[i];
                    merged->first->data()[m]  = old.first->data()[i];
                    merged->second->data()[m] = old.second->data()[i];
                    merged->lambda->data()[m] = old.lambda->data()[i];
                    for (int dd = 0; dd < 3; ++dd) merged->lambda_t->data()[dd][m] = old.lambda_t->data()[dd][i];
                    merged->gamma->data()[m] = old.gamma->data()[i];
                    i++;
                } else {
                    const idx_t c             = tk[j];
                    merged->kind->data()[m]   = ck[c];
                    merged->first->data()[m]  = cf[c];
                    merged->second->data()[m] = cs[c];
                    merged->lambda->data()[m] = 0;
                    for (int dd = 0; dd < 3; ++dd) merged->lambda_t->data()[dd][m] = 0;
                    merged->gamma->data()[m] = 1;
                    j++;
                }
                m++;
            }

            pairs = merged;
            return (int)n_taken;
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
            const int                 npp = lin.nodes_per_pair;
            const idx_t* const* const ln  = lin.nodes->data();
            for (const idx_t a : pc_nodes) node_pc[a] = -1;

            pc_entries.clear();
            pc_entries.reserve(npp * lin.size);
            for (ptrdiff_t q = 0; q < lin.size; ++q)
                for (int a = 0; a < npp; ++a)
                    if (a == 0 || ln[a][q] != ln[0][q]) pc_entries.emplace_back(ln[a][q], (idx_t)(npp * q + a));
            std::sort(pc_entries.begin(), pc_entries.end());

            pc_nodes.clear();
            pc_ptr.assign(1, 0);
            pc_slot.resize(pc_entries.size());
            for (size_t k = 0; k < pc_entries.size(); ++k) {
                if (k == 0 || pc_entries[k].first != pc_entries[k - 1].first) {
                    if (k) pc_ptr.push_back((count_t)k);
                    pc_nodes.push_back(pc_entries[k].first);
                }
                pc_slot[k] = pc_entries[k].second;
            }
            if (!pc_entries.empty()) pc_ptr.push_back((count_t)pc_entries.size());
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
            if (qlin->nodes_per_pair == 5) {
                contact_team_apply_n<5>(team, x, y, dot);
            } else {
                contact_team_apply_n<4>(team, x, y, dot);
            }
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
            if (!block_diag || (ptrdiff_t)block_diag->size() != 6 * nn) block_diag = create_host_buffer<real_t>(6 * nn);
            return block_diag->data();
        }

        void create_cg() {
            cg = sfem::create_cg<real_t>(A, EXECUTION_SPACE_HOST);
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
            for (ptrdiff_t i = 0; i < n; ++i) {
                rhs->data()[i] = -g->data()[i];
                p->data()[i]   = 0;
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
            const ptrdiff_t n = n_dofs();
            real_t* const   q = Ap->data();
            std::fill(q, q + n, real_t(0));
            A->apply(p->data(), q);
            return al_dot(n, p->data(), q);
        }

        // ------------------------------------------------------------------------------------ Lagrangian

        /// g = gradient of the Lagrangian at y (zero on the prescribed dofs), the pairs' kernels into M3 if
        /// asked; returns |g|
        real_t gradient(const ALLinearised& lin, const real_t* const x, const real_t* const SFEM_RESTRICT y, const real_t mu, const bool all_pairs, const bool kernels) {
            SFEM_TRACE_SCOPE("ALSelfContactSolver::gradient");
            const ptrdiff_t n  = n_dofs();
            real_t* const   gg = g->data();
            std::fill(gg, gg + n, real_t(0));
            f->update(y);
            if (f->gradient(y, gg) != SFEM_SUCCESS) SFEM_ERROR("ALSelfContactSolver: gradient failed\n");

            // The pairs' forces, then each node gathers its slots' in order (the sums of adding pair after pair)
            const ptrdiff_t np = std::max<ptrdiff_t>(lin.size, 1);
            if (!F || F->size() < 3 * np) F = create_host_buffer<real_t>(3 * np);
            if (kernels && (!M3 || M3->size() < 9 * np)) M3 = create_host_buffer<real_t>(9 * np);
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

            const ptrdiff_t n        = n_dofs();
            const auto      distance = [&](const real_t* const SFEM_RESTRICT z) {
                real_t m = 0;
                for (ptrdiff_t v = 0; v < nn; ++v) {
                    const real_t a = z[3 * v] - x0[3 * v], b = z[3 * v + 1] - x0[3 * v + 1], c = z[3 * v + 2] - x0[3 * v + 2];
                    m = std::max(m, a * a + b * b + c * c);
                }
                return std::sqrt(m);
            };
            *hit = false;

            real_t* const pp = p->data();
            real_t* const xs = xtrial->data();
            const auto    L  = [&](const real_t* const z) { return bulk_value(z) + al_energy(lin, mu, opts.friction, x0, u_n->data(), z); };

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
                        slope = al_dot(n, g->data(), pp);
                        // Only a local, descending step with positive curvature along it: an indefinite tangent can
                        // descend far through parts of the surface outside the active set
                        ok = std::isfinite(slope) && slope < 0 && al_max_abs(n, pp) <= newton_cap;
                        if (ok && kind == 2) ok = curvature() > 0;
                    }
                    if (!ok) projected = true;
                }

                if (!ok) {
                    if (use_cg && !jacobi_ready) {
                        assemble(y, true, lin, block_diagonal_buffer());
                        block_jacobi(nullptr, lin);
                    } else {
                        assemble(y, true, lin);
                    }
                    if (!direction(false)) SFEM_ERROR("ALSelfContactSolver: projected tangent not positive definite\n");
                    slope = al_dot(n, g->data(), pp);
                }

                real_t r = 1, E1 = INFINITY;
                {
                    SFEM_TRACE_SCOPE("ALSelfContactSolver::line_search");
                    for (int ls = 0; ls < 40; ++ls) {
                        for (ptrdiff_t i = 0; i < n; ++i) xs[i] = y[i] + r * pp[i];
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
                           al_max_abs(n, pp), r, E1);
                }

                if (ok && r < real_t(1) / 64) {
                    projected = true;  // the line search failed on the exact tangent: again from y
                    continue;
                }

                // A full solve stays within radius of x: the last update is cut back to the boundary (bisection on
                // its length; radially if y was outside already) and the solve ends
                if (exact && radius > 0) {
                    for (ptrdiff_t i = 0; i < n; ++i) xs[i] = y[i] + r * pp[i];
                    if (distance(xs) > radius) {
                        if (distance(y) >= radius) {
                            const real_t s = radius / distance(y);
                            for (ptrdiff_t i = 0; i < n; ++i) y[i] = x0[i] + s * (y[i] - x0[i]);
                        } else {
                            real_t lo = 0, hi = r;
                            for (int b = 0; b < 30; ++b) {
                                const real_t mid = (lo + hi) / 2;
                                for (ptrdiff_t i = 0; i < n; ++i) xs[i] = y[i] + mid * pp[i];
                                if (distance(xs) <= radius) {
                                    lo = mid;
                                } else {
                                    hi = mid;
                                }
                            }
                            for (ptrdiff_t i = 0; i < n; ++i) y[i] += lo * pp[i];
                        }
                        *hit = true;
                        return it + 1;
                    }
                }

                for (ptrdiff_t i = 0; i < n; ++i) y[i] += r * pp[i];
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

        auto mesh = f->space()->mesh();
        if (f->execution_space() != EXECUTION_SPACE_HOST || mesh->comm()->size() > 1 || mesh->n_blocks() != 1 ||
            (mesh->element_type(0) != smesh::TET4 && mesh->element_type(0) != smesh::HEX8) || mesh->spatial_dimension() != 3 ||
            f->space()->block_size() != 3) {
            fprintf(stderr, "ALSelfContactSolver: a single block of TET4 or HEX8 elements in 3D, on the host and one rank\n");
            return nullptr;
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
        impl.nn    = mesh->n_nodes();
        impl.ne    = mesh->n_elements();
        impl.element_type = mesh->element_type(0);

        const ptrdiff_t nn = impl.nn, ne = impl.ne;
        impl.elements      = mesh->elements(0);
        impl.X             = create_host_buffer<real_t>(3 * nn);
        {
            const smesh::geom_t* const* const pts = mesh->points()->data();
            real_t* const                     XX  = impl.X->data();
            for (ptrdiff_t i = 0; i < nn; ++i)
                for (int d = 0; d < 3; ++d) XX[3 * i + d] = pts[d][i];
        }
        if (impl.element_type == smesh::HEX8) {
            // Positively oriented: the trilinear map's Jacobian at the corners and the centre, and at the Gauss points
            const idx_t* const* const ev = impl.elements->data();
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
            impl.Dinv                    = create_host_buffer<real_t>(9 * ne);
            const idx_t* const* const ev = impl.elements->data();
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
        impl.fixed = create_host_buffer<char>(3 * nn);

        impl.committed = ALPairs::create(0);
        impl.pairs     = impl.committed;
        impl.u_n       = create_host_buffer<real_t>(3 * nn);

        // Surface (skin) and sccd
        impl.surface         = smesh::skin(mesh);
        impl.surface_to_body = impl.surface->node_mapping();
        impl.faces           = impl.surface->elements(0);
        impl.sv.face_nodes   = (int)impl.faces->extent(0);
        if (impl.sv.face_nodes != 3 && impl.sv.face_nodes != 4) {
            fprintf(stderr, "ALSelfContactSolver: the skin has faces of %d nodes (triangles or quads expected)\n", impl.sv.face_nodes);
            return nullptr;
        }
        impl.ccd             = sccd::CCD<real_t>::create(impl.surface);
        impl.ccd->initialize();
        impl.edges      = impl.ccd->edges();
        impl.sv         = al_surface_view(impl.surface_to_body->data(), impl.faces->data(), impl.edges->data(), (int)impl.faces->extent(0));

        const ptrdiff_t ns = impl.surface->n_nodes();
        impl.p0            = create_host_buffer<real_t>(3, ns);
        impl.p1            = create_host_buffer<real_t>(3, ns);
        impl.vertex_toi    = create_host_buffer<real_t>(ns);

        // Median reference edge length (numpy convention for an even count)
        {
            const ptrdiff_t           n_edges = impl.edges->extent(1);
            const idx_t* const* const ev      = impl.edges->data();
            const idx_t* const        map     = impl.surface_to_body->data();
            const real_t* const       XX      = impl.X->data();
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

        for (auto* b : {&impl.g, &impl.p, &impl.rhs, &impl.xtrial, &impl.xh, &impl.xa, &impl.d, &impl.d_prev, &impl.Ap, &impl.pos}) *b = create_host_buffer<real_t>(3 * nn);

        // Direct solves on small systems, CG on large ones (sparse Cholesky fill grows faster than the dofs)
        auto linear = options.linear;
        if (linear == ALSelfContactOptions::Linear::AUTO) {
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
            impl.fused   = options.fused;
        } else {
#ifdef SFEM_ENABLE_CHOLMOD
            impl.cholmod = CholmodSolver::create();
#endif
        }
        impl.opts.linear = linear;
        return ret;
    }

    int ALSelfContactSolver::set_start(const real_t* const u) {
        std::memcpy(impl_->u_n->data(), u, impl_->n_dofs() * sizeof(real_t));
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
        impl.pairs        = impl.committed->clone();
        const real_t* xn  = impl.u_n->data();
        real_t* const x   = impl.pos->data();
        real_t* const xh  = impl.xh->data();
        real_t* const xa  = impl.xa->data();
        real_t* const d   = impl.d->data();
        real_t* const dp  = impl.d_prev->data();
        std::memcpy(x, xn, n * sizeof(real_t));
        std::memcpy(xh, u, n * sizeof(real_t));

        // Penalty from the conditioning: C_mu max diag of the projected tangent at the step's start
        real_t mu = 0;
        {
            real_t* const D = impl.block_diagonal_buffer();
            std::fill(D, D + 6 * impl.nn, real_t(0));
            impl.f->set_tangent_projection(true);
            const int err = impl.f->hessian_block_diag_sym(xn, D);
            impl.f->set_tangent_projection(false);
            if (err != SFEM_SUCCESS) {
                report.status = NonlinearReport::Status::STEP_FAILED;
                return report;
            }
            real_t dmax = 0;
            for (ptrdiff_t a = 0; a < impl.nn; ++a) dmax = std::max({dmax, D[6 * a], D[6 * a + 3], D[6 * a + 5]});
            mu = params.C_mu * dmax;
        }

        ALSelfContactStats info;
        const long         linear_its0 = impl.linear_its;
        real_t             beta = 1, alpha = 0, prev = INFINITY, mu0 = mu, alpha_prev = 0;
        bool               free = false, have_prev = false, softened = false;
        int                floored = 0;
        std::vector<real_t> xh_prev;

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

            impl.active = create_host_buffer<int>(std::max<ptrdiff_t>(lin.size, 1));
            real_t dn, dtn;
            al_update_multipliers(lin, mu, params.friction, x, xn, xh, &dn, &dtn, impl.active->data());
            al_store_multipliers(lin, impl.active->data(), params.Gamma, *impl.pairs);

            ptrdiff_t n_active = 0;
            real_t    cmin     = 0;
            al_gap_stats(lin, impl.active->data(), x, xn, xh, &n_active, &cmin);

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
                for (ptrdiff_t i = 0; i < n; ++i) xe[i] = x[i] + w * (xh[i] - x[i]);
                n_impacts = impl.impacts(x, xe, c_kind, c_first, c_second, c_toi);
                for (ptrdiff_t c = 0; c < n_impacts; ++c) c_toi->data()[c] *= w;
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
            for (ptrdiff_t c = 0; c < n_impacts; ++c)
                if (c_toi->data()[c] <= 1) alpha = std::min(alpha, params.ccd_fraction * c_toi->data()[c]);
            while (alpha > 0) {
                for (ptrdiff_t i = 0; i < n; ++i) xa[i] = x[i] + alpha * (xh[i] - x[i]);
                if (impl.min_det_jacobian(xa) > 0) break;
                alpha /= 2;
            }

            const int added = impl.update_active_set(n_impacts, c_kind, c_first, c_second, c_toi, vertex_cap);
            free            = alpha == 1;

            if (hit) {
                info.trust_hits++;
                if (params.trust_adaptive) radius = (!free || added > 0) ? std::max(radius / 2, radius_min) : std::min(radius * 2, radius_max);
            }

            for (ptrdiff_t i = 0; i < n; ++i) d[i] = xh[i] - x[i];

            // Once caught up, x is a fixed point of x -> xh(x): secant slope sl ~ lambda - 1 along d, alpha = -1 / sl
            // when the map oscillates
            const real_t omega_min = 0.05;
            real_t       omega     = 1;
            bool         clipped   = false;
            if (exact && free && have_prev) {
                real_t num = 0, den = 0;
                for (ptrdiff_t i = 0; i < n; ++i) {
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
                std::memcpy(dp, d, n * sizeof(real_t));
                alpha_prev = alpha;
                have_prev  = true;
            } else {
                have_prev = false;
            }

            real_t caught = 0;
            for (ptrdiff_t i = 0; i < n; ++i) {
                x[i] += alpha * (xh[i] - x[i]);
                caught = std::max(caught, std::abs(xh[i] - x[i]));
            }

            if (k + 1 >= params.kmin) beta *= 1 - alpha;

            real_t ref = 0;
            for (ptrdiff_t i = 0; i < lin.size; ++i) ref = std::max(ref, lin.lambda->data()[i]);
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
                const bool have = !xh_prev.empty();
                if (!have) xh_prev.resize(n);
                real_t moved = 0;
                for (ptrdiff_t i = 0; have && i < n; ++i) moved = std::max(moved, std::abs(xh[i] - xh_prev[i]));
                std::memcpy(xh_prev.data(), xh, n * sizeof(real_t));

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
        for (ptrdiff_t i = 0; i < impl.pairs->size; ++i) info.n_active += impl.pairs->lambda->data()[i] > 0;
        if (impl.pairs->size) {
            auto   lin = impl.linearise(x);
            real_t m   = INFINITY;
            for (ptrdiff_t i = 0; i < lin.size; ++i) m = std::min(m, lin.c0->data()[i] + params.delta);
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
        std::memcpy(u, x, n * sizeof(real_t));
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
        if (impl.qstore) ledger.add(C::TANGENT_VALUES, impl.qstore->bytes(), host);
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
        // The body's reference geometry
        ledger.add(C::GEOMETRY, impl.X);
        ledger.add(C::GEOMETRY, impl.Dinv);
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
        std::memcpy(impl.u_n->data(), u, impl.n_dofs() * sizeof(real_t));
        impl.committed = impl.pairs;
        if (!impl.opts.check_intersections) return SFEM_SUCCESS;
        intersections(u, &impl.stats.crossings, &impl.stats.inverted);
        if (impl.stats.crossings || impl.stats.inverted) {
            fprintf(stderr, "ALSelfContactSolver: %ld surface edge-face crossings, %ld inverted elements\n", (long)impl.stats.crossings,
                    (long)impl.stats.inverted);
            return SFEM_FAILURE;
        }
        return SFEM_SUCCESS;
    }

    int ALSelfContactSolver::intersections(const real_t* const u, ptrdiff_t* const n_crossings, ptrdiff_t* const n_inverted) const {
        SFEM_TRACE_SCOPE("ALSelfContactSolver::intersections");

        const auto&               impl    = *impl_;
        const ptrdiff_t           n_faces = impl.faces->extent(1);
        const ptrdiff_t           n_edges = impl.edges->extent(1);
        const idx_t* const* const fv      = impl.faces->data();
        const idx_t* const* const ev      = impl.edges->data();
        const idx_t* const        map     = impl.surface_to_body->data();
        const real_t* const       XX      = impl.X->data();

        // Positions of the surface's vertices (body numbering, AoS, only those read)
        std::vector<real_t> xs(3 * impl.nn);
        const ptrdiff_t     ns = impl.surface->n_nodes();
#pragma omp parallel for
        for (ptrdiff_t i = 0; i < ns; ++i)
            for (int d = 0; d < 3; ++d) xs[3 * map[i] + d] = XX[3 * map[i] + d] + u[3 * map[i] + d];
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

        const real_t tol   = real_t(1e-9) * impl.h * impl.h * impl.h;
        ptrdiff_t    count = 0;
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
                if (nf == 4 ? al_segment_crosses_quad(P, Q, &x[3 * fn[0]], &x[3 * fn[1]], &x[3 * fn[2]], &x[3 * fn[3]], real_t(1e-12) * impl.h)
                            : al_segment_crosses_triangle(P, Q, &x[3 * fn[0]], &x[3 * fn[1]], &x[3 * fn[2]], tol)) {
                    count++;
                }
            }
        }

        *n_crossings = count;
        impl.min_det_jacobian(u, n_inverted);
        return SFEM_SUCCESS;
    }

    // ---------------------------------------------------------------------------------------- checkpoints

    int ALSelfContactSolver::write_state(Checkpoint& c) const {
        const auto&     impl = *impl_;
        const ALPairs&  P    = *impl.committed;
        const size_t    n = (size_t)impl.n_dofs(), K = (size_t)P.size;
        const auto      host = MEMORY_SPACE_HOST;
        int             err  = c.put_numbers("al_self", {{"n_dofs", (double)n}, {"n_pairs", (double)K}});
        err                  = err || c.put_bytes("al_self.u_n", impl.u_n->data(), n * sizeof(real_t), host);
        err                  = err || c.put_bytes("al_self.kind", P.kind->data(), K * sizeof(int), host);
        err                  = err || c.put_bytes("al_self.first", P.first->data(), K * sizeof(idx_t), host);
        err                  = err || c.put_bytes("al_self.second", P.second->data(), K * sizeof(idx_t), host);
        err                  = err || c.put_bytes("al_self.lambda", P.lambda->data(), K * sizeof(real_t), host);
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
        int             err  = c.get_bytes("al_self.u_n", impl.u_n->data(), impl.n_dofs() * sizeof(real_t), host);
        err                  = err || c.get_bytes("al_self.kind", P->kind->data(), K * sizeof(int), host);
        err                  = err || c.get_bytes("al_self.first", P->first->data(), K * sizeof(idx_t), host);
        err                  = err || c.get_bytes("al_self.second", P->second->data(), K * sizeof(idx_t), host);
        err                  = err || c.get_bytes("al_self.lambda", P->lambda->data(), K * sizeof(real_t), host);
        for (int d = 0; d < 3; ++d) err = err || c.get_bytes("al_self.lambda_t" + std::to_string(d), P->lambda_t->data()[d], K * sizeof(real_t), host);
        err = err || c.get_bytes("al_self.gamma", P->gamma->data(), K * sizeof(real_t), host);
        if (err) return SFEM_FAILURE;
        impl.committed = P;
        impl.pairs     = P;
        return SFEM_SUCCESS;
    }

}  // namespace sfem
