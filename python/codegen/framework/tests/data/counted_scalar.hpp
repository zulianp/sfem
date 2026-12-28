// A scalar that counts its operations, and arguments for a generated kernel of it.
#pragma once
#include "kernel_diagnostics.hpp"
#include "sfem_base.hpp"

#include <cmath>
#include <cstdio>
#include <type_traits>

namespace sfem {
    namespace codegen {

        inline KernelOperations tally{};

        struct Counted {
            double value;
            bool   literal;
            constexpr Counted() : value(0), literal(true) {}
            constexpr Counted(const double v, const bool l) : value(v), literal(l) {}
            // The geometry comes in float, and no literal does.
            template <class T, class = std::enable_if_t<std::is_arithmetic_v<T>>>
            constexpr Counted(const T v) : value((double)v), literal(!std::is_same_v<T, float>) {}
            constexpr operator double() const { return value; }
            Counted  &operator+=(const Counted &b);
            Counted  &operator-=(const Counted &b);
            Counted  &operator*=(const Counted &b);
            Counted  &operator/=(const Counted &b);
        };

// The compiler folds a quotient of literals, how a kernel spells a rational number, and a product of them:
// a point's weight.
#define COUNTED_OPERATOR(op, kind)                                        \
    constexpr Counted operator op(const Counted &a, const Counted &b) {   \
        const bool folded = a.literal && b.literal && (#op[0] == '/' || #op[0] == '*'); \
        if (!folded) tally.kind++;                                        \
        return Counted(a.value op b.value, folded);                       \
    }                                                                     \
    template <class T, class = std::enable_if_t<std::is_arithmetic_v<T>>> \
    constexpr Counted operator op(const Counted &a, const T b) {          \
        return a op Counted(b);                                           \
    }                                                                     \
    template <class T, class = std::enable_if_t<std::is_arithmetic_v<T>>> \
    constexpr Counted operator op(const T a, const Counted &b) {          \
        return Counted(a) op b;                                           \
    }                                                                     \
    inline Counted &Counted::operator op## = (const Counted &b) { return *this = *this op b; }
        COUNTED_OPERATOR(+, add)
        COUNTED_OPERATOR(-, add)
        COUNTED_OPERATOR(*, mul)
        COUNTED_OPERATOR(/, div)
#undef COUNTED_OPERATOR
        constexpr Counted operator-(const Counted &a) { return Counted(-a.value, a.literal); }

#define COUNTED_FUNCTION(name, kind, result) \
    inline Counted name(const Counted &a) {  \
        tally.kind++;                        \
        return Counted(result, false);       \
    }
        COUNTED_FUNCTION(sqrt, sqrt, std::sqrt(a.value))
        COUNTED_FUNCTION(exp, exp, std::exp(a.value))
        COUNTED_FUNCTION(log, log, std::log(a.value))
        COUNTED_FUNCTION(sfem_log1p, log, std::log1p(a.value))
        COUNTED_FUNCTION(sfem_rcbrt, pow, 1 / std::cbrt(a.value))
#undef COUNTED_FUNCTION
        inline Counted pow(const Counted &a, const Counted &b) {
            tally.pow++;
            return Counted(std::pow(a.value, b.value), false);
        }

    }  // namespace codegen
}  // namespace sfem

namespace std {
    inline sfem::codegen::Counted sqrt(const sfem::codegen::Counted &a) { return sfem::codegen::sqrt(a); }
    inline sfem::codegen::Counted exp(const sfem::codegen::Counted &a) { return sfem::codegen::exp(a); }
    inline sfem::codegen::Counted log(const sfem::codegen::Counted &a) { return sfem::codegen::log(a); }
    inline sfem::codegen::Counted pow(const sfem::codegen::Counted &a, const sfem::codegen::Counted &b) {
        return sfem::codegen::pow(a, b);
    }
}  // namespace std

namespace sfem {
    namespace codegen {

        // A few elements that share nodes, 27 nodes at most, and values around one.
        enum { VALUES = 4096, STREAMS = 32 };
        static idx_t                node_ids[64];
        static idx_t               *elements[64];
        static geom_t               points_data[3][64];
        static const geom_t *const  points[3] = {points_data[0], points_data[1], points_data[2]};
        static float                float_points_data[3][64];
        static const float *const   float_points[3] = {float_points_data[0], float_points_data[1], float_points_data[2]};
        static float                geometry[VALUES];
        static geom_t               geometry_data[10][64];  // what a walk reads: an adjugate and a determinant at most
        static const geom_t *const  geometry_streams[10] = {geometry_data[0], geometry_data[1], geometry_data[2], geometry_data[3],
                                                            geometry_data[4], geometry_data[5], geometry_data[6], geometry_data[7],
                                                            geometry_data[8], geometry_data[9]};
        static Counted              input[STREAMS][VALUES];
        static Counted              output[VALUES];
        static const Counted *const input_rows[3]  = {input[0], input[1], input[2]};
        static Counted *const       output_rows[3] = {output, output, output};
        static Counted              scalar(1.25, false);
        static int                  next_input = 0;

        static const Counted *in() { return input[next_input++ % STREAMS]; }

        static double around_one() {
            static unsigned state = 1;
            state                 = state * 1103515245u + 12345u;
            return 0.9 + 0.2 * ((state >> 16) & 0x7fff) / 32768.0;
        }

        static void set_up() {
            for (int i = 0; i < 64; i++) {
                node_ids[i] = i;
                elements[i] = &node_ids[i];
                for (int d = 0; d < 3; d++) points_data[d][i] = float_points_data[d][i] = (float)around_one();
            }
            for (float &v : geometry) v = (float)around_one();
            for (auto &stream : geometry_data)
                for (geom_t &v : stream) v = (geom_t)around_one();
            for (auto &stream : input)
                for (Counted &v : stream) v = Counted(around_one(), false);
        }

        // The lanes of a walk, which computes all of a block whatever it is filled with.
        static constexpr int WALK_LANES = 128 / (int)sizeof(Counted);

        // One element is what two cost more than one, or two blocks than one, by lane: what a kernel does once
        // per block is left out.
        template <class Kernel>
        static int compare(const char *name, const KernelOperations &record, const int lanes, Kernel kernel) {
            long executed[2][8];
            for (int n = 1; n <= 2; n++) {
                tally      = KernelOperations{};
                next_input = 0;
                kernel((ptrdiff_t)n * lanes);
                const long counts[8] = {tally.add, tally.mul, tally.div, tally.sqrt, tally.pow, tally.exp, tally.log, tally.trig};
                for (int k = 0; k < 8; k++) executed[n - 1][k] = counts[k];
            }
            const long recorded[8] = {
                    record.add, record.mul, record.div, record.sqrt, record.pow, record.exp, record.log, record.trig};
            bool equal = true;
            for (int k = 0; k < 8; k++) executed[1][k] = (executed[1][k] - executed[0][k]) / lanes;
            for (int k = 0; k < 8; k++) equal = equal && recorded[k] == executed[1][k];
            printf("%s %s:", equal ? "equal" : "DIFFERENT", name);
            for (int k = 0; k < 8; k++) printf(" %ld/%ld", recorded[k], executed[1][k]);
            printf("\n");
            return equal ? 0 : 1;
        }

    }  // namespace codegen
}  // namespace sfem
