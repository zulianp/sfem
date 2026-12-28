#ifndef SFEM_INDEPENDENT_SET_HPP
#define SFEM_INDEPENDENT_SET_HPP

#include <cstdint>

#include "sfem_aliases.hpp"
#include "sfem_base.hpp"

namespace sfem {

    /// A node's state while an independent set grows, the same on host and device: in the set, out of
    /// it, or undecided with its priority in between.
    using SetState                    = int64_t;
    constexpr SetState SET_STATE_IN  = 0;
    constexpr SetState SET_STATE_OUT = INT64_MAX;

    SFEM_HOST_DEVICE inline uint64_t mix_bits(uint64_t x) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        return x * 0x2545F4914F6CDD1Dull;
    }

    /// Drawn again in every round, the node's number (32 bits) telling equal draws apart.
    SFEM_HOST_DEVICE inline SetState set_priority(const int round, const idx_t node) {
        const uint64_t draw = mix_bits(mix_bits(uint64_t(round) + 1) ^ mix_bits(uint64_t(node) + 1)) >> 33;
        return SetState((draw << 32) | (uint64_t(node) + 1));
    }

    /// The start of the eigenvalue estimate: uniform in [-1/2, 1/2), the same on host and device.
    SFEM_HOST_DEVICE inline real_t random_entry(const uint64_t i) {
        uint64_t x = i * 0x9E3779B97F4A7C15ull;
        x          = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        return real_t(double(x >> 11) / double(1ull << 53) - 0.5);
    }

}  // namespace sfem

#endif  // SFEM_INDEPENDENT_SET_HPP
