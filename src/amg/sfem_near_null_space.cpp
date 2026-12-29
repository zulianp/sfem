#include "sfem_near_null_space.hpp"

#include <algorithm>

#include "sfem_amg_halo.hpp"
#include "sfem_fresh_buffer.hpp"

#ifdef SFEM_ENABLE_CUDA
#include "smesh_device_buffer.hpp"
#endif

namespace sfem {

    NearNullSpace near_null_space(const int                     components,
                                  const SharedBuffer<geom_t *> &points,
                                  const SharedBuffer<mask_t>   &held,
                                  const AMGHalo *const          halo) {
        NearNullSpace ret;
        ret.held = held;
        if (components == 1) return ret;
        ret.modes         = components == 2 ? 3 : 6;
        ret.points        = points;
        const ptrdiff_t n     = halo ? halo->owned() : points->extent(1);
        const ptrdiff_t total = halo ? halo->comm()->sum(n) : n;
        for (int d = 0; d < components; ++d) {
            const geom_t *const x   = points->data()[d];
            double              sum = 0;
#pragma omp parallel for simd schedule(static) reduction(+ : sum)
            for (ptrdiff_t i = 0; i < n; ++i) sum += x[i];
            if (halo) sum = halo->comm()->sum(sum);
            // Of all threads the same: rounded to the coordinates' precision.
            ret.center[d] = float(sum / double(total));
        }
        return ret;
    }

    namespace {
        template <int B, int M>
        void evaluate(const Modes &modes, const ptrdiff_t n, double *const out) {
            for (ptrdiff_t i = 0; i < n; ++i) {
                double v[B * M];
                modes.at<B, M>(i, v);
                for (int e = 0; e < B * M; ++e) out[i * B * M + e] = v[e];
            }
        }
    }  // namespace

    SharedBuffer<double> evaluate(const NearNullSpace &space, const ptrdiff_t n_nodes, const int components) {
        auto       ret = create_host_buffer<double>(n_nodes * components * space.modes);
        const auto to  = ret->data();
        if (space.stored) {
            std::copy(space.stored->data(), space.stored->data() + ret->size(), to);
            return ret;
        }
        switch (components * 10 + space.modes) {
            case 11:
                evaluate<1, 1>(space.view(), n_nodes, to);
                break;
            case 23:
                evaluate<2, 3>(space.view(), n_nodes, to);
                break;
            case 33:
                evaluate<3, 3>(space.view(), n_nodes, to);
                break;
            case 36:
                evaluate<3, 6>(space.view(), n_nodes, to);
                break;
            default:
                SFEM_ERROR("near null space: %d modes of %d components\n", space.modes, components);
        }
        return ret;
    }

    NearNullSpace copy_to_host(const NearNullSpace &space) {
        NearNullSpace ret = space;
        if (space.held) ret.held = copy_to_host(space.held);
        if (space.stored) ret.stored = copy_to_host(space.stored);
#ifdef SFEM_ENABLE_CUDA
        if (space.points && space.points->mem_space() == smesh::MEMORY_SPACE_DEVICE) ret.points = smesh::to_host(space.points);
#endif
        return ret;
    }

}  // namespace sfem
