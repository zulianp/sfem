#ifndef SFEM_PRECISION_HPP
#define SFEM_PRECISION_HPP

namespace sfem {

    /// A constant that depends on the precision of T, such as a tolerance or the step of a finite difference: what
    /// serves in float64 can be below the rounding of float32.
    template <typename T>
    constexpr T by_precision(const double float64, const double float32) {
        static_assert(sizeof(T) == 4 || sizeof(T) == 8, "T is float32 or float64");
        return T(sizeof(T) == 4 ? float32 : float64);
    }

}  // namespace sfem

#endif  // SFEM_PRECISION_HPP
