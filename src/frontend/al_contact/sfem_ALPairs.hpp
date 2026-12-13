#ifndef SFEM_AL_PAIRS_HPP
#define SFEM_AL_PAIRS_HPP

#include "sfem_aliases.hpp"
#include "sfem_base.hpp"

#include <memory>

namespace sfem {

    /// The active set of the augmented-Lagrangian self-contact: primitive pairs of the surface sorted by
    /// (kind, first, second), with their normal multiplier, friction multiplier (3D, in the tangent plane of
    /// the last linearisation) and weight. Vertex-face: first is a surface vertex, second a surface face;
    /// edge-edge: first < second are surface edges (as numbered by sccd); edge-face (quad skins): first an
    /// edge, second a face; face-face (quad skins): first < second faces. Bilinear quads are curved, so an
    /// edge can first touch a face, or a face a face, inside both: those contacts are pairs of their own.
    struct ALPairs {
        enum Kind : int { VERTEX_FACE = 0, EDGE_EDGE = 1, EDGE_FACE = 2, FACE_FACE = 3 };

        ptrdiff_t             size{0};
        SharedBuffer<int>     kind;
        SharedBuffer<idx_t>   first;
        SharedBuffer<idx_t>   second;
        SharedBuffer<real_t>  lambda;
        SharedBuffer<real_t*> lambda_t;  // 3 x size
        SharedBuffer<real_t>  gamma;

        /// size pairs (zero-filled) in the memory of es
        static std::shared_ptr<ALPairs> create(const ptrdiff_t size, const ExecutionSpace es = EXECUTION_SPACE_HOST);
        /// A copy, in the same memory (on the device, ordered on stream)
        std::shared_ptr<ALPairs> clone(void* const stream = nullptr) const;
        ExecutionSpace           execution_space() const;
        /// The pairs in the memory of es (themselves if they are there)
        std::shared_ptr<ALPairs> to(const ExecutionSpace es) const;
    };

    /// Lexicographic order of pair keys (kind, first, second)
    SFEM_HOST_DEVICE SFEM_INLINE bool al_key_less(const int ka, const idx_t fa, const idx_t sa, const int kb, const idx_t fb, const idx_t sb) {
        if (ka != kb) return ka < kb;
        if (fa != fb) return fa < fb;
        return sa < sb;
    }

}  // namespace sfem

#endif  // SFEM_AL_PAIRS_HPP
