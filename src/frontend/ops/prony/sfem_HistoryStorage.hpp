#pragma once

#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

#include "sfem_base.hpp"
#include "sfem_config.h"
#include "sfem_logger.hpp"
#include "smesh_codec_quant.hpp"

namespace sfem {

    /// How integration-point history is stored.
    ///
    /// Arithmetic always runs in `real_t`; only the store is reduced.  The
    /// history of a long Prony series dominates the memory of a viscoelastic
    /// solve -- m terms cost m * n_components * n_qp values per element -- so
    /// the store is where precision is worth trading, and where it is traded
    /// is the caller's choice.  `FULL` is the default.
    ///
    /// The scaled formats carry one `scaling_t` per stored tensor and element,
    /// derived from the max-abs of that tensor over its components and
    /// integration points and recomputed whenever the tensor is written.
    ///
    /// The mean-deviation formats store, per tensor, component and group of
    /// points, the mean in `history_mean_t`, and code only each value's
    /// deviation from it, under the scaled codec's per-(tensor, element)
    /// scale.  A group is an element's points, or on a one-point element a run
    /// of consecutive elements (`QuadratureState`).  The rounding is then
    /// relative to how much the history varies over a group rather than to its
    /// size: the quantized tangent's mean+deviation, applied to the history.
    ///
    /// The grid format codes every value of a stored tensor on one power-of-two
    /// grid, x = q 2^L (smesh's quantisation grid), whose step follows a
    /// tolerance relative to the tensor's running maximum over the store: the
    /// same absolute accuracy everywhere, rather than relative to each element.
    /// The running maximum only grows, so the step only coarsens, and only when
    /// the maximum crosses a power of two: a value that does not change keeps
    /// its code from one step to the next.
    enum class HistoryStorage {
        FULL,            ///< real_t
        FLOAT32,         ///< float
        FLOAT16,         ///< half_t, unscaled: overflows to inf above 65504, so only for values known to stay below it
        FLOAT16_SCALED,  ///< half_t with a power-of-two scale per tensor and element
        INT16_SCALED,    ///< symmetric 16-bit quantisation, one scale per tensor and element
        INT8_SCALED,     ///< symmetric 8-bit quantisation, one scale per tensor and element
        FLOAT16_MD,      ///< a mean per group, the deviations as FLOAT16_SCALED
        INT8_MD,         ///< a mean per group, the deviations as INT8_SCALED
        QUANT_GRID,      ///< int32 codes on one power-of-two grid per tensor (history_tolerance)
        QUANT_BLOCK      ///< QUANT_GRID's codes packed per block of elements (sfem_PackedHistory.hpp)
    };

    /// How an integer code is rounded when the history is written: to the
    /// nearest code, or stochastically, up with the probability of the
    /// remainder.  Stochastic rounding is unbiased, so an increment below half a
    /// step is not lost on average: the rounding error of a slowly relaxing term
    /// walks rather than drifts.  Its random numbers are a hash of the write and
    /// the value's position, so runs repeat bit for bit, on any thread count.
    enum class HistoryRounding { NEAREST, STOCHASTIC };

    HistoryRounding history_rounding_from_string(const std::string &name);
    const char     *to_string(const HistoryRounding rounding);

    /// The type a mean-deviation store holds its means in.
    using history_mean_t = float;

    namespace prony {
        /// The largest group of one-point elements a mean is taken over; a power of two.
        static constexpr int MAX_ELEMENTS_PER_MEAN = 64;

        /// The means of a mean-deviation store, unused by every other codec: those of
        /// tensor t at data + t * n_components * n_groups, component c of group g at
        /// [c * n_groups + g], group g being the points of elements [g * elements,
        /// (g + 1) * elements).  `elements` divides MAX_ELEMENTS_PER_MEAN.
        struct Means {
            history_mean_t *data{nullptr};
            int             n_qp{1};
            int             elements{1};
            ptrdiff_t       n_groups{0};

            ptrdiff_t       per_tensor(const ptrdiff_t rows) const { return rows / n_qp * n_groups; }
            history_mean_t *tensor(const int t, const ptrdiff_t rows) const { return data + t * per_tensor(rows); }
        };

        /// How the rows (component, point) of a state enter the squared Frobenius norm of its
        /// tensors: a symmetric tensor's off-diagonal components, those from `n_diagonal` on, count
        /// twice. An element may hold several tensors of `n_components` at a point, one after the
        /// other.
        struct TensorRows {
            int                       n_qp{1};
            int                       n_diagonal{1};
            int                       n_components{1};
            SFEM_DEVICE_INLINE real_t weight(const ptrdiff_t row) const {
                return (row / n_qp) % n_components < n_diagonal ? real_t(1) : real_t(2);
            }
        };
    }  // namespace prony

    HistoryStorage history_storage_from_string(const std::string &name);
    const char    *to_string(const HistoryStorage storage);
    std::size_t    bytes_per_value(const HistoryStorage storage);
    bool           is_scaled(const HistoryStorage storage);
    bool           is_mean_deviation(const HistoryStorage storage);
    bool           is_grid(const HistoryStorage storage);
    bool           is_integer(const HistoryStorage storage);
    /// Whether the store packs its codes (QUANT_BLOCK): its tensors are not arrays of a codec's
    /// storage_t, so the pointwise loops and `dispatch_history_codec` do not apply to it.
    bool           is_packed(const HistoryStorage storage);

    namespace prony {
        /// A uniform number in [0, 1) from a write's seed and a value's position: splitmix64.
        /// One definition for the host and the device loops, so both draw the same numbers.  In float64
        /// whatever real_t is, and added there: in float32 the largest numbers round to 1, and the sum
        /// x + u rounds up more often than x's fraction says once x is large.
        SFEM_DEVICE_INLINE double uniform(const uint64_t seed, const uint64_t k) {
            uint64_t z = seed + (k + 1) * 0x9e3779b97f4a7c15ull;
            z          = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
            z          = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
            z          = z ^ (z >> 31);
            return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
        }

        /// A scaled codec's tensors below this are stored as zero: the scale of a smaller one, a float, and its inverse
        /// leave the numbers of real_t, and the codes come back infinite or not a number. A held load takes a fast
        /// term's history there in some thirty steps.
        constexpr double SMALLEST_SCALED = 1.0 / (1ull << 50) / (1ull << 50);  // 2^-100

        /// The step of a grid store: the largest power of two 2^L with 2^(L-1) <= tolerance *
        /// max_abs (smesh's level_for_bound), so the rounding error is at most that; one while
        /// the tensor is zero.
        SFEM_DEVICE_INLINE real_t grid_step(const real_t max_abs, const real_t tolerance) {
            const int L = smesh::compression::level_for_bound(static_cast<double>(tolerance) * static_cast<double>(max_abs));
            if (L == INT32_MIN) return 1;
            return static_cast<real_t>(smesh::compression::pow2i(L));
        }

        /// The finest tolerance a grid store takes: its codes stay within 32 bits.
        constexpr double MIN_GRID_TOLERANCE = 1.0 / 1073741824.0;  // 2^-30

        /// The step of a grid store's write: `requested`, a power of two (an error budget's,
        /// PronyRelaxation::Options::history_error_budget), but no finer than MIN_GRID_TOLERANCE of
        /// the running maximum; with no request (0), the tolerance's.
        SFEM_DEVICE_INLINE real_t write_step(const real_t max_abs, const real_t tolerance, const real_t requested) {
            if (requested > 0) {
                const real_t finest = grid_step(max_abs, static_cast<real_t>(MIN_GRID_TOLERANCE));
                return requested > finest ? requested : finest;
            }
            return grid_step(max_abs, tolerance);
        }

        /// The running maximum as a grid store keeps it, in a scaling_t: rounded up, never below
        /// the value, so the step taken from it at the next write is never finer than this
        /// write's (rounded to nearest, it could fall below a power of two that `max_abs` was
        /// above, halving the step and re-coding every unchanged value).
        inline scaling_t grid_max(const real_t max_abs) {
            scaling_t m = static_cast<scaling_t>(max_abs);
            if (static_cast<real_t>(m) < max_abs) m = std::nextafter(m, std::numeric_limits<scaling_t>::infinity());
            return m;
        }
    }  // namespace prony
    /// A codec is a compile-time policy for the pointwise loops: the loops are
    /// templated on it and the runtime `HistoryStorage` picks one once, at the
    /// boundary, in `dispatch_history_codec` -- never per value.
    ///
    /// encode(v, inv_scale) and decode(s, scale) take the scale of the tensor
    /// the value belongs to; unscaled codecs ignore it.
    template <typename T>
    struct CastCodec {
        using storage_t                        = T;
        static constexpr bool   scaled         = false;
        static constexpr bool   mean_deviation = false;
        static constexpr bool   grid           = false;
        static constexpr bool   integer        = false;
        static inline real_t    decode(const T s, const real_t) { return static_cast<real_t>(s); }
        static inline T         encode(const real_t v, const real_t) { return static_cast<T>(v); }
        static inline scaling_t scale_for(const real_t) { return 1; }
    };

    /// half_t under a power-of-two scale: the largest magnitude of the tensor
    /// is mapped to at most 2^14, which leaves headroom below FP16_MAX and keeps
    /// the smallest normal half at 2^-28 of it.  A power of two makes the
    /// rescaling exact, so the only error is half's own rounding.
    struct ScaledHalfCodec {
        using storage_t                      = half_t;
        static constexpr bool scaled         = true;
        static constexpr bool mean_deviation = false;
        static constexpr bool grid           = false;
        static constexpr bool integer        = false;

        static inline real_t decode(const half_t s, const real_t scale) { return static_cast<real_t>(s) * scale; }
        static inline half_t encode(const real_t v, const real_t inv_scale) { return static_cast<half_t>(v * inv_scale); }

        static inline scaling_t scale_for(const real_t max_abs) {
            if (!(max_abs > prony::SMALLEST_SCALED)) return 1;
            // In double, as on the device, so both pick the same exponent in a float build.
            return static_cast<scaling_t>(std::exp2(std::ceil(std::log2(static_cast<double>(max_abs))) - 14));
        }
    };

    /// Symmetric integer quantisation: max_abs maps to the largest code, and
    /// the rounding error is at most scale / 2.
    template <typename T, int LARGEST_CODE>
    struct ScaledIntegerCodec {
        using storage_t                      = T;
        static constexpr bool scaled         = true;
        static constexpr bool mean_deviation = false;
        static constexpr bool grid           = false;
        static constexpr bool integer        = true;

        static inline real_t decode(const T s, const real_t scale) { return static_cast<real_t>(s) * scale; }

        static inline T encode(const real_t v, const real_t inv_scale) { return clamp(std::nearbyint(v * inv_scale)); }

        /// Rounded up with the probability of the remainder: u uniform in [0, 1).
        static inline T encode(const real_t v, const real_t inv_scale, const double u) {
            return clamp(std::floor(static_cast<double>(v * inv_scale) + u));
        }

        static inline T clamp(real_t code) {
            code = code > LARGEST_CODE ? LARGEST_CODE : (code < -LARGEST_CODE ? -LARGEST_CODE : code);
            return static_cast<T>(code);
        }

        static inline scaling_t scale_for(const real_t max_abs) {
            if (!(max_abs > prony::SMALLEST_SCALED)) return 1;
            return static_cast<scaling_t>(max_abs / LARGEST_CODE);
        }
    };

    /// int32 codes on a power-of-two grid per tensor (`HistoryStorage::QUANT_GRID`): the scale
    /// the loops hand it is the tensor's step, one for the whole tensor.
    struct GridCodec : ScaledIntegerCodec<int32_t, 2147483647> {
        static constexpr bool scaled = false;
        static constexpr bool grid   = true;
    };

    /// A scaled codec for the deviations from a mean the loops keep beside
    /// the codes; the codes and scales are the base codec's.
    template <class Base>
    struct MeanDeviationCodec : Base {
        static constexpr bool mean_deviation = true;
    };

    using FullCodec    = CastCodec<real_t>;
    using Float32Codec = CastCodec<float>;
    using Float16Codec = CastCodec<half_t>;
    using Int16Codec   = ScaledIntegerCodec<int16_t, 32767>;
    using Int8Codec    = ScaledIntegerCodec<int8_t, 127>;
    using Float16MeanDeviationCodec = MeanDeviationCodec<ScaledHalfCodec>;
    using Int8MeanDeviationCodec    = MeanDeviationCodec<Int8Codec>;

    /// Call `f(Codec{})` with the codec `storage` names.
    template <class F>
    decltype(auto) dispatch_history_codec(const HistoryStorage storage, F &&f) {
        switch (storage) {
            case HistoryStorage::FULL:
                return f(FullCodec{});
            case HistoryStorage::FLOAT32:
                return f(Float32Codec{});
            case HistoryStorage::FLOAT16:
                return f(Float16Codec{});
            case HistoryStorage::FLOAT16_SCALED:
                return f(ScaledHalfCodec{});
            case HistoryStorage::INT16_SCALED:
                return f(Int16Codec{});
            case HistoryStorage::INT8_SCALED:
                return f(Int8Codec{});
            case HistoryStorage::FLOAT16_MD:
                return f(Float16MeanDeviationCodec{});
            case HistoryStorage::INT8_MD:
                return f(Int8MeanDeviationCodec{});
            case HistoryStorage::QUANT_GRID:
                return f(GridCodec{});
            case HistoryStorage::QUANT_BLOCK:
                break;
        }

        SFEM_ERROR("dispatch_history_codec: unknown storage %d\n", static_cast<int>(storage));
        return f(FullCodec{});
    }

}  // namespace sfem
