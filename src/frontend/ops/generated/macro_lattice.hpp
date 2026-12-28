#pragma once

#include <cstddef>
#include <type_traits>

#ifndef SFEM_INLINE
#define SFEM_INLINE inline
#endif

namespace sfem {
namespace codegen {

// The n entries at `from`, the last one repeated up to VS of them.  A block is whole but for the last of a
// thread's share, and is then read where it is.
template <int VS, typename T>
static SFEM_INLINE const T *whole_block(const T *const from, const int n, T (&repeated)[VS]) {
  if (n == VS) return from;
  for (int lane = 0; lane < VS; ++lane) repeated[lane] = from[lane < n ? lane : n - 1];
  return repeated;
}

// A semi-structured element of level L is L^3 micro elements, a quadrilateral L^2, on a lattice whose nodes
// are numbered along the lines of x.
//
//   shapes(level, visit)           calls visit(shape) for every shape of micro element the level has, a
//                                  std::integral_constant;
//   elements(level, shape, visit)  calls visit(at) for every micro element of a shape, at[c] the node of its
//                                  corner c;
//   nodes(level, visit)            calls visit(node, inside) for every node, in order: one that is inside is
//                                  on no other element;
//   geometry(shape, g, s)          the metric or the Jacobian of a shape's micro elements from g, that of the
//                                  first shape's, where the element is affine: g itself or s, written.
//
// BLOCK_BYTES is what the lanes of a block take of one number: a cache line, and two for an element without
// a lattice, whose few nodes leave the scratch of twice as many small (a Grace node: 16 lanes are 5 to 10 %
// faster on a mesh of tetrahedra, and 8 to 9 % slower at levels 8 and 16).

// The micro elements are translates of one.
struct OneShape {
  static constexpr int N_SHAPES = 1;
  static constexpr int BLOCK_BYTES = 64;

  template <typename Visit>
  static SFEM_INLINE void shapes(const int, Visit &&visit) {
    visit(std::integral_constant<int, 0>{});
  }

  template <typename s_t, int N, int VS>
  static SFEM_INLINE auto geometry(std::integral_constant<int, 0>, const s_t (&g)[N][VS], s_t (&)[N][VS])
      -> const s_t (&)[N][VS] {
    return g;
  }
};

struct MacroHexahedron : OneShape {
  static constexpr int NS = 8;
  static constexpr int N_NEIGHBORS = 27;

  static SFEM_INLINE int n_nodes(const int level) { return (level + 1) * (level + 1) * (level + 1); }

  template <typename Visit>
  static SFEM_INLINE void elements(const int level, const int, Visit &&visit) {
    const int ny = level + 1;
    const int nz = ny * ny;
    for (int z = 0; z < level; ++z) {
      for (int y = 0; y < level; ++y) {
        for (int x = 0; x < level; ++x) {
          const int o = z * nz + y * ny + x;
          const int at[NS] = {o, o + 1, o + ny, o + ny + 1, o + nz, o + nz + 1, o + nz + ny, o + nz + ny + 1};
          visit(at);
        }
      }
    }
  }

  template <typename Visit>
  static SFEM_INLINE void nodes(const int level, Visit &&visit) {
    int node = 0;
    for (int z = 0; z <= level; ++z) {
      for (int y = 0; y <= level; ++y) {
        const bool inside = z > 0 && z < level && y > 0 && y < level;
        for (int x = 0; x <= level; ++x, ++node) visit(node, inside && x > 0 && x < level);
      }
    }
  }
};

struct MacroQuadrilateral : OneShape {
  static constexpr int NS = 4;
  static constexpr int N_NEIGHBORS = 9;

  static SFEM_INLINE int n_nodes(const int level) { return (level + 1) * (level + 1); }

  template <typename Visit>
  static SFEM_INLINE void elements(const int level, const int, Visit &&visit) {
    const int ny = level + 1;
    for (int y = 0; y < level; ++y) {
      for (int x = 0; x < level; ++x) {
        const int o = y * ny + x;
        const int at[NS] = {o, o + 1, o + ny, o + ny + 1};
        visit(at);
      }
    }
  }

  template <typename Visit>
  static SFEM_INLINE void nodes(const int level, Visit &&visit) {
    int node = 0;
    for (int y = 0; y <= level; ++y) {
      const bool inside = y > 0 && y < level;
      for (int x = 0; x <= level; ++x, ++node) visit(node, inside && x > 0 && x < level);
    }
  }
};

struct MacroTetrahedron {
  static constexpr int BLOCK_BYTES = 64;
  static constexpr int NS = 4;
  static constexpr int N_SHAPES = 6;
  static constexpr int N_NEIGHBORS = 27;

  struct Corner {
    int x, y, z;
  };

  // The corners of a shape from its first one: Bey's six tetrahedra of the lattice's cell, their nodes in
  // the order of the lattice, the last two swapped where that would turn them inside out.
  static constexpr Corner corner(const int shape, const int k) {
    constexpr Corner at[N_SHAPES][NS] = {{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}},
                                  {{0, 0, 0}, {1, 0, 0}, {0, 0, 1}, {1, -1, 1}},
                                  {{0, 0, 0}, {-1, 1, 0}, {0, 0, 1}, {0, 1, 0}},
                                  {{0, 0, 0}, {-1, 1, 0}, {-1, 0, 1}, {0, 0, 1}},
                                  {{0, 0, 0}, {0, -1, 1}, {1, -1, 1}, {0, 0, 1}},
                                  {{0, 0, 0}, {0, -1, 1}, {0, 0, 1}, {-1, 0, 1}}};
    return at[shape][k];
  }

  // How far the first corner is from the planes x = 0 and y = 0.
  static constexpr int x0(const int shape) {
    int m = 0;
    for (int k = 1; k < NS; ++k) m = corner(shape, k).x < -m ? -corner(shape, k).x : m;
    return m;
  }

  static constexpr int y0(const int shape) {
    int m = 0;
    for (int k = 1; k < NS; ++k) m = corner(shape, k).y < -m ? -corner(shape, k).y : m;
    return m;
  }

  // The matrix of a shape's edges is one of integers with determinant one, and so is its inverse: entry
  // (r, c), a cofactor.
  static constexpr int edge(const int shape, const int d, const int k) {
    const Corner c = corner(shape, k + 1);
    return d == 0 ? c.x : (d == 1 ? c.y : c.z);
  }

  static constexpr int inverse(const int shape, const int r, const int c) {
    const int r1 = (r + 1) % 3, r2 = (r + 2) % 3, c1 = (c + 1) % 3, c2 = (c + 2) % 3;
    return edge(shape, c1, r1) * edge(shape, c2, r2) - edge(shape, c1, r2) * edge(shape, c2, r1);
  }

  // The sum of K * x, of those K that are not zero: a compiler keeps the addition of a zero.
  template <int K, int... Ks, typename s_t, typename... Rest>
  static SFEM_INLINE s_t combine(const s_t x, const Rest... rest) {
    if constexpr (((Ks == 0) && ...)) {
      if constexpr (K == 1) {
        return x;
      } else if constexpr (K == -1) {
        return -x;
      } else {
        return s_t(K) * x;
      }
    } else if constexpr (K == 0) {
      return combine<Ks...>(rest...);
    } else {
      return combine<K>(x) + combine<Ks...>(rest...);
    }
  }

  template <int S, int R, int C, typename s_t>
  static SFEM_INLINE s_t metric_entry(const s_t (&f)[6]) {
    constexpr int a[3] = {inverse(S, R, 0), inverse(S, R, 1), inverse(S, R, 2)};
    constexpr int b[3] = {inverse(S, C, 0), inverse(S, C, 1), inverse(S, C, 2)};
    return combine<a[0] * b[0],
                   a[0] * b[1] + a[1] * b[0],
                   a[0] * b[2] + a[2] * b[0],
                   a[1] * b[1],
                   a[1] * b[2] + a[2] * b[1],
                   a[2] * b[2]>(f[0], f[1], f[2], f[3], f[4], f[5]);
  }

  template <int S, typename s_t, int VS>
  static SFEM_INLINE auto geometry(std::integral_constant<int, S>, const s_t (&g)[6][VS], s_t (&s)[6][VS])
      -> const s_t (&)[6][VS] {
#pragma omp simd
    for (int lane = 0; lane < VS; ++lane) {
      const s_t f[6] = {g[0][lane], g[1][lane], g[2][lane], g[3][lane], g[4][lane], g[5][lane]};
      s[0][lane] = metric_entry<S, 0, 0>(f);
      s[1][lane] = metric_entry<S, 0, 1>(f);
      s[2][lane] = metric_entry<S, 0, 2>(f);
      s[3][lane] = metric_entry<S, 1, 1>(f);
      s[4][lane] = metric_entry<S, 1, 2>(f);
      s[5][lane] = metric_entry<S, 2, 2>(f);
    }
    return s;
  }

  template <int S, int R, typename s_t, int VS>
  static SFEM_INLINE void adjugate_row(const s_t (&g)[10][VS], s_t (&s)[10][VS]) {
    for (int d = 0; d < 3; ++d) {
#pragma omp simd
      for (int lane = 0; lane < VS; ++lane) {
        s[R * 3 + d][lane] =
            combine<inverse(S, R, 0), inverse(S, R, 1), inverse(S, R, 2)>(g[d][lane], g[3 + d][lane], g[6 + d][lane]);
      }
    }
  }

  // The adjugate by rows, then the determinant.
  template <int S, typename s_t, int VS>
  static SFEM_INLINE auto geometry(std::integral_constant<int, S>, const s_t (&g)[10][VS], s_t (&s)[10][VS])
      -> const s_t (&)[10][VS] {
    adjugate_row<S, 0>(g, s);
    adjugate_row<S, 1>(g, s);
    adjugate_row<S, 2>(g, s);
#pragma omp simd
    for (int lane = 0; lane < VS; ++lane) s[9][lane] = g[9][lane];
    return s;
  }

  template <int S = 0, typename Visit>
  static SFEM_INLINE void shapes(const int level, Visit &&visit) {
    if (x0(S) + y0(S) < level) visit(std::integral_constant<int, S>{});
    if constexpr (S + 1 < N_SHAPES) shapes<S + 1>(level, visit);
  }

  static SFEM_INLINE int n_nodes(const int level) { return (level + 1) * (level + 2) * (level + 3) / 6; }

  static SFEM_INLINE int node(const int level, const int x, const int y, const int z) {
    const int m = level - z;
    return n_nodes(level) - n_nodes(m) + (m + 1) * (m + 2) / 2 - (m - y + 1) * (m - y + 2) / 2 + x;
  }

  template <typename Visit>
  static SFEM_INLINE void elements(const int level, const int shape, Visit &&visit) {
    const int x = x0(shape);
    for (int z = 0; z < level; ++z) {
      for (int y = y0(shape); y + z < level; ++y) {
        const int n = level - z - y - x;
        if (n <= 0) break;
        int at[NS];
        for (int k = 0; k < NS; ++k) {
          const Corner c = corner(shape, k);
          at[k] = node(level, x + c.x, y + c.y, z + c.z);
        }
        for (int e = 0; e < n; ++e) {
          visit(at);
          for (int k = 0; k < NS; ++k) ++at[k];
        }
      }
    }
  }

  template <typename Visit>
  static SFEM_INLINE void nodes(const int level, Visit &&visit) {
    int node = 0;
    for (int z = 0; z <= level; ++z) {
      for (int y = 0; y + z <= level; ++y) {
        const int n = level - z - y;
        for (int x = 0; x <= n; ++x, ++node) visit(node, z > 0 && y > 0 && x > 0 && x < n);
      }
    }
  }
};

// An element without a lattice: itself, whatever the level.
template <int N_NODES>
struct OneElement : OneShape {
  static constexpr int BLOCK_BYTES = 128;
  static constexpr int NS = N_NODES;
  static constexpr int N_NEIGHBORS = N_NODES;

  static SFEM_INLINE int n_nodes(const int) { return NS; }

  template <typename Visit>
  static SFEM_INLINE void elements(const int, const int, Visit &&visit) {
    int at[NS];
    for (int k = 0; k < NS; ++k) at[k] = k;
    visit(at);
  }

  template <typename Visit>
  static SFEM_INLINE void nodes(const int, Visit &&visit) {
    for (int k = 0; k < NS; ++k) visit(k, false);
  }
};

}  // namespace codegen
}  // namespace sfem
