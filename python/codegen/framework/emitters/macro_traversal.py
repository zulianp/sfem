"""The macro-element traversal of a semi-structured mesh, printed.

`plans/macro_traversal.py` decides which kernels exist; the block they call and the
geometry they compute are the emitter's of the element (`energy_codegen.py`).
"""

import re

from codegen.framework.emitters.cprinter import parameter_list_lines
from codegen.framework.emitters.kernel_prologue import discard_unused, kernel_constant
from codegen.framework.emitters.runtime_typed_abi import runtime_typed_entry_point_lines
from codegen.framework.plans import quadrature_fields
from codegen.framework.plans.conventions import (
    abi_geometry_name,
    with_team_element_range,
    with_team_element_range_arguments,
)
from codegen.framework.targets import current_target


#: What a kernel that adds to nodes is told about them: which ones the threads share, of how many
#: threads (`ElementShare`).
NODE_SHARING_PARAMETERS = ("const int sharing_threads", "const uint8_t *const RSTR shared_nodes")
NODE_SHARING_ARGUMENTS = ("sharing_threads", "shared_nodes")


def element_share_header_source():
    """A thread's share of a mesh's elements (`element_share.hpp`), for the kernels and for
    whoever marks the nodes the shares have in common (`sfem_NodeSharing.hpp`)."""
    return """#pragma once

#include <cstddef>
#include <cstdint>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef SFEM_INLINE
#define SFEM_INLINE inline
#endif

namespace sfem {
namespace codegen {

// The calling thread's share [begin, end) of a region's elements, whole blocks of GRAIN of them.
//
// An atomic addition costs as much as the arithmetic of a node of a linear element, and most nodes are only
// ever added to by one thread: with the elements along a curve, all but those on the surface of the shares.
// `shared_nodes` marks these, a byte per node, for the shares of `sharing_threads` threads; without it, or
// in a region of another number of threads, any node may be shared.
struct ElementShare {
  static constexpr ptrdiff_t GRAIN = 8;

  ptrdiff_t begin{0}, end{0};

  static constexpr ptrdiff_t n_grains(const ptrdiff_t n) { return (n + GRAIN - 1) / GRAIN; }

  ElementShare(const ptrdiff_t first, const ptrdiff_t last, const int sharing_threads = 0,
               const uint8_t *const shared_nodes = nullptr) {
    int nt = 1, t = 0;
#ifdef _OPENMP
    nt = omp_get_num_threads();
    t = omp_get_thread_num();
#endif
    const ptrdiff_t grains = n_grains(last - first);
    begin = first + grains * t / nt * GRAIN;
    end = first + grains * (t + 1) / nt * GRAIN;
    if (end > last) end = last;
    marked_ = nt == 1 || (sharing_threads == nt && shared_nodes);
    shared_ = nt == 1 ? nullptr : shared_nodes;
  }

  // Whether another thread may add to the node too.
  SFEM_INLINE bool shares(const ptrdiff_t node) const { return !marked_ || (shared_ && shared_[node]); }

 private:
  bool marked_;
  const uint8_t *shared_;
};

}  // namespace codegen
}  // namespace sfem
"""


def macro_lattice_header_source(item=None):
    """The lattice of a semi-structured element, by its lines (`macro_lattice.hpp`), `item` the index over a batch."""
    return re.sub(r"\blane\b", item or current_target().work_item_index(), """#pragma once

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
""")


def _lanes(indent, *body):
    """`body` for every macro element of a block: always all of them, `VS`."""
    item = current_target().work_item_index()
    return [
        "%s#pragma omp simd" % indent,
        "%sfor (int %s = 0; %s < VS; ++%s) {" % (indent, item, item, item),
        *("%s  %s" % (indent, line) for line in body),
        "%s}" % indent,
    ]


def _streams(qualifier, field, extent, components, n_nodes, node="pk_%s + (at[%d] * %s + %d) * VS"):
    """Pointers to the streams of a micro element, where the macro elements are gathered."""
    return "%ss_t *b%s_streams[NS * %s] = {%s};" % (
        qualifier,
        field,
        extent,
        ", ".join(
            node % (field, shape, extent, d) for shape in range(n_nodes) for d in range(len(components))
        ),
    )


def _field_scratch_lines(scratch, optional):
    """Where a field is gathered; an energy at the state alone reads no direction, and gathers none."""
    head, call = scratch.rstrip(";").split(" = ")
    return (
        (
            "    const int n_along = nsteps == 1 && steps[0] == s_t(0) ? 0 : VS;",
            "%s = n_along ? %s : pk_u;" % (head, call),
        )
        if optional
        else (scratch,)
    )


def _gather_lines(plan, output_extent, item):
    """The nodes of a block of macro elements, `[node][component][macro element]`: a node's
    components together, as they are stored."""
    return [
        "      for (int k = 0; k < n_macro_nodes; ++k) {",
        *(
            line
            for _reads in plan.gathers
            for line in (
                "        idx_t repeated[VS];",
                "        const idx_t *const RSTR node = sfem::codegen::whole_block<VS>(macro_elements[k] + evb, n_filled, repeated);",
            )
        ),
        *(
            line
            for _geometry in plan.computed_geometry
            for line in (
                "        for (int d = 0; d < ND; ++d) {",
                "          s_t *const RSTR to = pk_coordinates + (k * ND + d) * VS;",
                *_lanes("          ", "to[%s] = s_t(points[d][node[%s]]);" % (item, item)),
                "        }",
            )
        ),
        *(
            line
            for field, _slot in plan.fields
            for line in (
                "        for (int %s = 0; %s < %s; ++%s) {"
                % (item, item, "n_along" if field in plan.optional_fields else "VS", item),
                "          const ptrdiff_t at = ptrdiff_t(node[%s]) * %s_stride;" % (item, field),
                "          for (int d = 0; d < NC; ++d) pk_%s[(k * NC + d) * VS + %s] = %s_components[d][at];"
                % (field, item, field),
                "        }",
            )
        ),
        *(
            "        for (int i = 0; i < %s * VS; ++i) pk_out[k * %s * VS + i] = s_t(0);" % (output_extent, output_extent)
            for _output in plan.nodal_outputs
        ),
        "      }",
    ]


def _scatter_lines(plan, output_extent, source_builder, item):
    """The macro elements' field into the global one, a node at a time, atomically only where
    another thread adds too; or their energies, summed by grains of a share."""
    lines = []
    for _output in plan.nodal_outputs:
        add = "out_components[d][to] += from[d * VS + %s];" % item
        lines.extend(
            [
                "      Lattice::nodes(level, [&](const int k, const bool inside) {",
                "        const idx_t *const RSTR node = macro_elements[k] + evb;",
                "        const s_t *const RSTR from = pk_out + k * %s * VS;" % output_extent,
                "        for (int %s = 0; %s < n_filled; ++%s) {" % (item, item, item),
                "          const ptrdiff_t to = ptrdiff_t(node[%s]) * out_stride;" % item,
                "          if (inside || !share.shares(node[%s])) {" % item,
                "            for (int d = 0; d < %s; ++d) %s" % (output_extent, add),
                "          } else {",
                "            for (int d = 0; d < %s; ++d) {" % output_extent,
                *source_builder.atomic_update_lines(),
                "              %s" % add,
                "            }",
                "          }",
                "        }",
                "      });",
            ]
        )
    for _output in plan.steps_outputs:
        lines.extend(
            [
                "      static constexpr int GRAIN = (int)sfem::codegen::ElementShare::GRAIN;",
                "      for (int step = 0; step < nsteps; ++step) {",
                "        s_t *const RSTR of_step = value + (ptrdiff_t)step * sfem::codegen::ElementShare::n_grains(nelements);",
                "        for (int first = 0; first < n_filled; first += GRAIN) {",
                "          s_t sum = 0;",
                "          for (int %s = first; %s < MIN(first + GRAIN, n_filled); ++%s) sum += pk_value[step * VS + %s];"
                % (item, item, item, item),
                "          of_step[(evb + first) / GRAIN] = sum;",
                "        }",
                "      }",
            ]
        )
    return lines


def _macro_geometry_lines(streams, parameter, item):
    """The geometry of the first shape in each macro element of the block."""
    return [
        "      s_t of_macro[%d][VS];" % len(streams),
        "      for (int k = 0; k < %d; ++k) {" % len(streams),
        "        geom_t repeated[VS];",
        "        const geom_t *const RSTR from = sfem::codegen::whole_block<VS>(%s[k] + evb, n_filled, repeated);" % parameter,
        *_lanes("        ", "of_macro[k][%s] = s_t(from[%s]);" % (item, item)),
        "      }",
    ]


def _shape_geometry_lines(streams):
    return [
        "        s_t of_other[%d][VS];" % len(streams),
        "        const auto &of_shape = Lattice::geometry(shape, of_macro, of_other);",
        *("        const s_t *const RSTR b%s = of_shape[%d];" % (stream, index) for index, stream in enumerate(streams)),
    ]


def _each_micro_element_lines(block_lines, output_extent, outputs, n_nodes, item):
    """The block at every place of the lattice, reading and adding where the macro elements are gathered."""
    return [
        "        Lattice::elements(level, shape, [&](const int *const RSTR at) {",
        *("  %s" % line if line else line for line in block_lines(_streams("", "out", output_extent, outputs, n_nodes))),
        "        });",
    ]


def _one_micro_element_lines(block_lines, output_extent, outputs, n_nodes, item):
    """The block once: with constant geometry and no field to read, the micro elements of a shape add
    the same at every place of the lattice."""
    return [
        "        s_t of_element[NS * %s * VS] = {};" % output_extent,
        *block_lines(
            _streams("", "out", output_extent, outputs, n_nodes, node="of_%.0selement + (%d * %s + %d) * VS")
        ),
        "        Lattice::elements(level, shape, [&](const int *const RSTR at) {",
        "          for (int i = 0; i < NS; ++i) {",
        "            for (int d = 0; d < %s; ++d) {" % output_extent,
        "              const s_t *const RSTR from = of_element + (i * %s + d) * VS;" % output_extent,
        "              s_t *const RSTR to = pk_out + (at[i] * %s + d) * VS;" % output_extent,
        *_lanes("              ", "to[%s] += from[%s];" % (item, item)),
        "            }",
        "          }",
        "        });",
    ]


#: By whether the micro elements of a shape all add the same.
_MICRO_ELEMENTS = {False: _each_micro_element_lines, True: _one_micro_element_lines}

#: The lanes a block runs over: all, unless it reads a store that ends with the last element.
_BLOCK_LANES = {False: "VS", True: "n_filled"}


def macro_kernel_lines(
    plan,
    public_name,
    components,
    dim,
    n_nodes,
    n_qp,
    geometry_streams,
    geometry_parameter,
    material_parameters,
    reference_lines,
    block_geometry_lines,
    block_call,
    source_builder,
    block_outputs=(),
    streams=(),
    entry_points=("macro",),
):
    """One macro-element kernel and its entry points.

    A lane is a macro element: `VS` of them are gathered side by side, and the element's
    block runs over their micro elements one place in the lattice after the other, reading
    and adding where they were gathered.  The lanes past the last macro element repeat it.

    `geometry_streams` are the geometry arguments of the block in order, one cached value
    of each per macro element in `geometry_parameter`, its first shape's; a kernel that computes
    its geometry does so with `block_geometry_lines`.  `block_call(outputs)` is the call of
    the element's block.  `block_outputs` are the numbers the block forms per node where they
    are not the field's components, `streams` the fields stored per quadrature point it reads:
    those have no lanes past the last element.

    The lattice is a template argument: a mesh of elements is walked as `OneElement`, whose
    level the compiler knows.
    """
    target = current_target()
    item = target.work_item_index()
    outputs, output_extent = tuple(block_outputs) or tuple(components), "NO" if block_outputs else "NC"
    params = with_team_element_range(
        [
            "const int level",
            "const ptrdiff_t nelements",
            "const ptrdiff_t nnodes",
            "idx_t **const RSTR macro_elements",
            "const geom_t *const *const RSTR %s" % geometry_parameter,
            *("const s_t %s" % name for name in material_parameters),
            *quadrature_fields.mesh_parameters(streams),
            *(
                param
                for field, _slot in plan.fields
                for param in (
                    "const ptrdiff_t %s_stride" % field,
                    *("const s_t *const RSTR %s%s" % (field, component) for component in components),
                )
            ),
            *(
                param
                for _output in plan.nodal_outputs
                for param in (
                    "const ptrdiff_t out_stride",
                    *("s_t *const RSTR out%s" % component for component in outputs),
                    *NODE_SHARING_PARAMETERS,
                )
            ),
            *(
                param
                for _output in plan.steps_outputs
                for param in ("const int nsteps", "const s_t *const RSTR steps", "s_t *const RSTR value")
            ),
        ],
        target,
    )
    begin, end = target.mesh_element_bounds()
    scratch = "    s_t *const RSTR pk_%s = sfem::codegen::thread_scratch<s_t>(%d, (size_t)%s * (size_t)%s * VS);"

    def block_lines(out_streams):
        return [
            "        const int ne = %s;" % _BLOCK_LANES[bool(streams)],
            *("        %s" % _streams("const ", field, "NC", components, n_nodes) for field, _slot in plan.fields),
            *("        %s" % out_streams for _output in plan.nodal_outputs),
            *(
                line
                for _geometry in plan.computed_geometry
                for line in (
                    "        s_t bcoordinate_data[NS * ND][VS];",
                    *("        s_t badj%d[NQ * VS];" % component for component in range(dim * dim)),
                    "        s_t bdet0[NQ * VS];",
                    "        for (int shape_node = 0; shape_node < NS; ++shape_node) {",
                    "          for (int d = 0; d < ND; ++d) {",
                    "            const s_t *const RSTR from = pk_coordinates + (at[shape_node] * ND + d) * VS;",
                    "            s_t *const RSTR to = bcoordinate_data[shape_node * ND + d];",
                    *_lanes("            ", "to[%s] = from[%s];" % (item, item)),
                    "          }",
                    "        }",
                    *block_geometry_lines,
                )
            ),
            "        %s"
            % block_call(
                [
                    *("b%s_streams" % field for field, _slot in plan.fields),
                    *("bout_streams" for _output in plan.nodal_outputs),
                    *(
                        argument
                        for _output in plan.steps_outputs
                        for argument in ("nsteps", "steps", "VS", "pk_value")
                    ),
                ]
            ),
        ]

    lines = [
        "",
        "namespace sfem {",
        "namespace codegen {",
        "",
        "template <typename Lattice, typename s_t>",
        "static SFEM_INLINE int %s_impl(" % public_name,
        *("    %s," % param for param in params[:-1]),
        "    %s" % params[-1],
        ") {",
        kernel_constant("NC", len(components), indent="  "),
        kernel_constant("NO", len(outputs), indent="  "),
        kernel_constant("ND", dim, indent="  "),
        kernel_constant("NQ", n_qp, indent="  "),
        kernel_constant("NS", n_nodes, indent="  "),
        kernel_constant("VS", "Lattice::BLOCK_BYTES / (int)sizeof(s_t)", indent="  "),
        discard_unused("nelements", indent="  "),
        discard_unused("nnodes", indent="  "),
        "  const int n_macro_nodes = Lattice::n_nodes(level);",
        *reference_lines,
        "",
        *source_builder.parallel_region_lines(),
        "  {",
        *(scratch % ("coordinates", 0, "ND", "n_macro_nodes") for _geometry in plan.computed_geometry),
        *(
            line
            for field, slot in plan.fields
            for line in (
                *_field_scratch_lines(scratch % (field, slot, "NC", "n_macro_nodes"), field in plan.optional_fields),
                "    const s_t *const %s_components[NC] = {%s};"
                % (field, ", ".join("%s%s" % (field, component) for component in components)),
            )
        ),
        *(
            line
            for _output in plan.nodal_outputs
            for line in (
                scratch % ("out", 3, output_extent, "n_macro_nodes"),
                "    s_t *const out_components[%s] = {%s};"
                % (output_extent, ", ".join("out%s" % component for component in outputs)),
            )
        ),
        *(scratch % ("value", 3, "nsteps", "1") for _output in plan.steps_outputs),
        "",
        "    const sfem::codegen::ElementShare share(%s);"
        % ", ".join([begin, end, *(argument for _output in plan.nodal_outputs for argument in NODE_SHARING_ARGUMENTS)]),
        "    for (ptrdiff_t evb = share.begin; evb < share.end; evb += VS) {",
        "      const int n_filled = (int)MIN((ptrdiff_t)VS, share.end - evb);",
        *_gather_lines(plan, output_extent, item),
        *("      for (int k = 0; k < nsteps * VS; ++k) pk_value[k] = s_t(0);" for _output in plan.steps_outputs),
        "",
        *(
            line
            for _geometry in plan.cached_geometry
            for line in _macro_geometry_lines(geometry_streams, geometry_parameter, item)
        ),
        "      Lattice::shapes(level, [&](const auto shape) {",
        *(
            line
            for _geometry in plan.cached_geometry
            for line in _shape_geometry_lines(geometry_streams)
        ),
        *_MICRO_ELEMENTS[plan.is_uniform](block_lines, output_extent, outputs, n_nodes, item),
        "      });",
        "",
        *_scatter_lines(plan, output_extent, source_builder, item),
        "    }",
        *source_builder.team_barrier_lines(),
        "  }",
        "  return SFEM_SUCCESS;",
        "}",
        "",
        "}  // namespace codegen",
        "}  // namespace sfem",
        "",
    ]
    return lines + [
        line
        for _entry_point in entry_points
        for line in runtime_typed_entry_point_lines(
            public_name,
            params,
            lambda scalar_type, arguments: [
                "  return sfem::codegen::%s_impl<sfem::codegen::%s, %s>(%s);"
                % (public_name, plan.lattice, scalar_type, ", ".join(arguments)),
            ],
        )
    ]


def mesh_entry_point_lines(
    plan,
    walk_name,
    public_name,
    public_params,
    shape_order,
    geometry_streams,
    material_parameters,
    streams,
    components,
    output_arguments,
):
    """The entry point of a mesh of elements: the walk at level 1.

    `shape_order` is the place in the mesh's connectivity of each node of the block,
    `output_arguments(scalar_type)` what the walk is given after the fields.
    """
    connectivity, prologue = "elements", []
    if tuple(shape_order) != tuple(range(len(shape_order))):
        connectivity = "ordered"
        prologue.append(
            "  idx_t *ordered[%d] = {%s};" % (len(shape_order), ", ".join("elements[%d]" % s for s in shape_order))
        )
    geometry = "points"
    for _geometry in plan.cached_geometry:
        geometry = "geometry"
        prologue.append(
            "  const geom_t *geometry[%d] = {%s};"
            % (len(geometry_streams), ", ".join(abi_geometry_name(stream) for stream in geometry_streams))
        )

    def arguments(scalar_type):
        return with_team_element_range_arguments(
            [
                "1",
                "nelements",
                "nnodes",
                connectivity,
                geometry,
                *material_parameters,
                *("(const %s *)%s" % (scalar_type, stream.name) for stream in streams),
                *(
                    argument
                    for field, _slot in plan.fields
                    for argument in (
                        "%s_stride" % field,
                        *("(const %s *)%s%s" % (scalar_type, field, component) for component in components),
                    )
                ),
                *output_arguments(scalar_type),
            ],
            current_target(),
        )

    return runtime_typed_entry_point_lines(
        public_name,
        public_params,
        lambda scalar_type, _arguments: [
            *prologue,
            "  return sfem::codegen::%s_impl<sfem::codegen::OneElement<%d>, %s>(%s);"
            % (walk_name, len(shape_order), scalar_type, ", ".join(arguments(scalar_type))),
        ],
        parameter_lines=parameter_list_lines,
    )
