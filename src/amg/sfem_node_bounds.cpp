#include "sfem_node_bounds.hpp"

#include <algorithm>

#include "sfem_API.hpp"

#ifdef SFEM_ENABLE_CUDA
#include "sfem_BLAS_cuda.hpp"
#include "sfem_node_bounds_cuda.hpp"
#endif

namespace sfem {

    NodeBounds NodeBounds::create(const SharedBuffer<idx_t> &nodes, const ptrdiff_t n, const ExecutionSpace es) {
        const ptrdiff_t size = ptrdiff_t(nodes->size());
        NodeBounds      ret;
        ret.held          = std::make_shared<HeldNormals>();
        ret.held->nodes   = nodes;
        ret.held->of_node = create_host_buffer<idx_t>(n);
        ret.held->normal  = create_buffer<real_t>(3 * size, es);
        ret.normal        = create_buffer<real_t>(3 * size, es);
        ret.bound         = create_buffer<real_t>(size, es);
        ret.blocked       = create_buffer<mask_t>(size, es);
        std::fill(ret.held->of_node->data(), ret.held->of_node->data() + n, SFEM_IDX_INVALID);
        for (ptrdiff_t k = 0; k < size; ++k) ret.held->of_node->data()[nodes->data()[k]] = idx_t(k);
#ifdef SFEM_ENABLE_CUDA
        if (es == EXECUTION_SPACE_DEVICE) {
            ret.held->nodes   = smesh::to_device(ret.held->nodes);
            ret.held->of_node = smesh::to_device(ret.held->of_node);
        }
#endif
        return ret;
    }

    void NodeBounds::set(const real_t *const *const normals,
                         const real_t *const        gap,
                         const mask_t *const        mask,
                         const real_t *const        lift) {
#ifdef SFEM_ENABLE_CUDA
        if (execution_space() == EXECUTION_SPACE_DEVICE) return d_node_bounds_set(*this, normals, gap, mask, lift);
#endif
        const idx_t *const nodes = held->nodes->data();
        real_t *const n = normal->data(), *const b = bound->data();
#pragma omp parallel for schedule(static)
        for (ptrdiff_t k = 0; k < size(); ++k) {
            const ptrdiff_t i = nodes[k];
            bool            constrained[3];
            for (int d = 0; d < 3; ++d) {
                constrained[d] = mask_get(3 * i + d, mask);
                n[3 * k + d]   = normals[d][k];
            }
            b[k] = gap[k];
            node_bounds::free_bound(constrained, &lift[3 * i], &n[3 * k], &b[k]);
        }
    }

    void NodeBounds::clip(const real_t *const x, real_t *const d) const {
#ifdef SFEM_ENABLE_CUDA
        if (execution_space() == EXECUTION_SPACE_DEVICE) return d_node_bounds_clip(*this, x, d);
#endif
        const mask_t *const stay  = blocked->data();
        const idx_t *const  nodes = held->nodes->data();
        const real_t *const n = normal->data(), *const b = bound->data();
#pragma omp parallel for schedule(static)
        for (ptrdiff_t k = 0; k < size(); ++k) {
            const ptrdiff_t i = 3 * ptrdiff_t(nodes[k]);
            node_bounds::clip(&n[3 * k], b[k], stay[k], &x[i], &d[i]);
        }
    }

    NodeBounds::Held NodeBounds::hold(const real_t *const x, const real_t *const g, real_t *const free) {
#ifdef SFEM_ENABLE_CUDA
        if (execution_space() == EXECUTION_SPACE_DEVICE) return d_node_bounds_hold(*this, x, g, free);
#endif
        const idx_t *const  nodes = held->nodes->data();
        const real_t *const n = normal->data(), *const b = bound->data();
        const mask_t *const stay  = blocked->data();
        real_t *const       h     = held->normal->data();
        ptrdiff_t           count = 0, changed = 0;
        real_t              leaving = 0;
#pragma omp parallel for schedule(static) reduction(+ : count, changed, leaving)
        for (ptrdiff_t k = 0; k < size(); ++k) {
            const ptrdiff_t     i   = 3 * ptrdiff_t(nodes[k]);
            const real_t *const nk  = &n[3 * k];
            const real_t        off = node_bounds::dot(nk, &g[i]);
            const bool          now = stay[k] || (off < 0 && node_bounds::at_bound(nk, b[k], &x[i]));
            if (now && off > 0) leaving += off * off;
            count += now;
            changed += now != node_bounds::is_held(&h[3 * k]);
            for (int d = 0; d < 3; ++d) h[3 * k + d] = now ? nk[d] : real_t(0);
            if (now) node_bounds::remove(nk, &free[i]);
        }
        return {count, changed, std::sqrt(leaving)};
    }

    void NodeBounds::block(const real_t *const x, const real_t *const d, const real_t reach) {
#ifdef SFEM_ENABLE_CUDA
        if (execution_space() == EXECUTION_SPACE_DEVICE) return d_node_bounds_block(*this, x, d, reach);
#endif
        const idx_t *const  nodes = held->nodes->data();
        const real_t *const n = normal->data(), *const b = bound->data(), *const h = held->normal->data();
#pragma omp parallel for schedule(static)
        for (ptrdiff_t k = 0; k < size(); ++k) {
            const ptrdiff_t i = 3 * ptrdiff_t(nodes[k]);
            if (node_bounds::is_blocked(&n[3 * k], b[k], &h[3 * k], &x[i], &d[i], reach)) blocked->data()[k] = 1;
        }
    }

    void NodeBounds::block_held() {
#ifdef SFEM_ENABLE_CUDA
        if (execution_space() == EXECUTION_SPACE_DEVICE) return d_node_bounds_block_held(*this);
#endif
        const real_t *const n = normal->data(), *const h = held->normal->data();
#pragma omp parallel for schedule(static)
        for (ptrdiff_t k = 0; k < size(); ++k) {
            blocked->data()[k] = node_bounds::is_held(&h[3 * k]) && node_bounds::is_held(&n[3 * k]);
        }
    }

    void NodeBounds::unblock() {
#ifdef SFEM_ENABLE_CUDA
        if (execution_space() == EXECUTION_SPACE_DEVICE) {
            d_memset(blocked->data(), 0, size() * sizeof(mask_t));
            return;
        }
#endif
        std::fill(blocked->data(), blocked->data() + size(), mask_t(0));
    }

    void NodeBounds::remove_held(real_t *const r) const {
#ifdef SFEM_ENABLE_CUDA
        if (execution_space() == EXECUTION_SPACE_DEVICE) return d_node_bounds_remove_held(*this, r);
#endif
        const idx_t *const  nodes = held->nodes->data();
        const real_t *const h     = held->normal->data();
#pragma omp parallel for schedule(static)
        for (ptrdiff_t k = 0; k < size(); ++k) node_bounds::remove(&h[3 * k], &r[3 * ptrdiff_t(nodes[k])]);
    }

    void NodeBounds::remove_held(real_t *const r, const ptrdiff_t begin, const ptrdiff_t end) const {
        const idx_t *const  place = held->of_node->data();
        const real_t *const h     = held->normal->data();
        for (ptrdiff_t i = begin; i < end; ++i) {
            if (place[i] != SFEM_IDX_INVALID) node_bounds::remove(&h[3 * ptrdiff_t(place[i])], &r[3 * i]);
        }
    }

    real_t NodeBounds::first_bound(const real_t *const x, const real_t *const d) const {
#ifdef SFEM_ENABLE_CUDA
        if (execution_space() == EXECUTION_SPACE_DEVICE) return d_node_bounds_first_bound(*this, x, d);
#endif
        const idx_t *const  nodes = held->nodes->data();
        const real_t *const n = normal->data(), *const b = bound->data(), *const h = held->normal->data();
        real_t least = std::numeric_limits<real_t>::infinity();
#pragma omp parallel for schedule(static) reduction(min : least)
        for (ptrdiff_t k = 0; k < size(); ++k) {
            const ptrdiff_t i    = 3 * ptrdiff_t(nodes[k]);
            const real_t    rate = node_bounds::dot(&n[3 * k], &d[i]);
            if (!(rate > 0) || node_bounds::is_held(&h[3 * k])) continue;
            least = std::min(least, std::max(real_t(0), b[k] - node_bounds::dot(&n[3 * k], &x[i])) / rate);
        }
        return least;
    }

    void hold_normals(const HeldNormals   &held,
                      const int            components,
                      const float *const   free_blocks,
                      float *const         blocks,
                      const ExecutionSpace es) {
        if (components != 3) SFEM_ERROR("hold_normals: %d components\n", components);
#ifdef SFEM_ENABLE_CUDA
        if (es == EXECUTION_SPACE_DEVICE) return d_hold_normals(held, free_blocks, blocks);
#endif
        const idx_t *const  nodes = held.nodes->data();
        const real_t *const h     = held.normal->data();
#pragma omp parallel for schedule(static)
        for (ptrdiff_t k = 0; k < ptrdiff_t(held.nodes->size()); ++k) {
            const ptrdiff_t i = 9 * ptrdiff_t(nodes[k]);
            node_bounds::hold_block(&h[3 * k], &free_blocks[i], &blocks[i]);
        }
    }

}  // namespace sfem
