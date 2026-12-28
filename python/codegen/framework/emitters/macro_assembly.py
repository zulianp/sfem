"""The assembly of a constant tangent on affine elements, printed.

Where the flux is linear and the geometry affine an element matrix is arithmetic on a
handful of numbers (`AffineModeKernelPlan.element_matrix`), and the micro elements of one
shape in a macro element share it.  What is left is the matrix's own work: finding a row's
columns and adding to them.  A node of a macro element is one row, so the columns of a
micro element's node are looked for once per macro element rather than once per micro
element, and next to a row of the same make-up mostly not at all.

A mesh of elements is a lattice of one element.  Rows are owned (`owner_computes.hpp`): no
atomics.  The matrix of a scalar field on such a mesh goes row by row instead: what a row takes
from an element's metric is less work than finding the element's rows.
"""

from codegen.framework.emitters.cprinter import parameter_list_lines
from codegen.framework.emitters.runtime_typed_abi import runtime_typed_entry_point_lines
from codegen.framework.plans.conventions import abi_geometry_name
from codegen.framework.targets import current_target


def macro_assembly_header_source():
    """The walk over macro elements and their rows (`macro_assembly.hpp`)."""
    target = current_target()
    return """#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "macro_lattice.hpp"
#include "owner_computes.hpp"

namespace sfem {
namespace codegen {

// The rows of a macro element of one level: for each of its nodes the micro elements it is a corner of, and
// its neighbors in them.
template <typename Lattice>
struct MacroRows {
  struct Part {
    int shape, corner;
    int at[Lattice::NS];  // Where the corners of the micro element are among the node's neighbors
    bool operator==(const Part &o) const {
      return shape == o.shape && corner == o.corner && std::equal(at, at + Lattice::NS, o.at);
    }
  };

  int n_nodes;
  int *part_ptr;       // [n_nodes + 1]
  int *neighbor_ptr;   // [n_nodes + 1]
  int *neighbor;       // Nodes of the macro element
  Part *part;
  bool *repeats;       // Whether a node has the parts of the one before it: the same row at other columns

  explicit MacroRows(const int level) : n_nodes(Lattice::n_nodes(level)) {
    part_ptr = alloc<int>(n_nodes + 1);
    neighbor_ptr = alloc<int>(n_nodes + 1);
    repeats = alloc<bool>(n_nodes);
    std::fill(part_ptr, part_ptr + n_nodes + 1, 0);
    each(level, [&](const int, const int *const at) {
      for (int a = 0; a < Lattice::NS; ++a) ++part_ptr[at[a] + 1];
    });
    for (int k = 0; k < n_nodes; ++k) part_ptr[k + 1] += part_ptr[k];
    part = alloc<Part>(part_ptr[n_nodes]);
    neighbor = alloc<int>(part_ptr[n_nodes] * Lattice::NS);

    // The parts first with the nodes themselves, then with their places among the neighbors.
    int *const filled = alloc<int>(n_nodes);
    std::fill(filled, filled + n_nodes, 0);
    each(level, [&](const int shape, const int *const at) {
      for (int a = 0; a < Lattice::NS; ++a) {
        Part &p = part[part_ptr[at[a]] + filled[at[a]]++];
        p.shape = shape;
        p.corner = a;
        std::copy(at, at + Lattice::NS, p.at);
      }
    });
    std::free(filled);

    neighbor_ptr[0] = 0;
    for (int k = 0; k < n_nodes; ++k) {
      Part *const first = part + part_ptr[k], *const last = part + part_ptr[k + 1];
      int *const begin = neighbor + neighbor_ptr[k];
      int *end = begin;
      for (const Part *p = first; p < last; ++p) end = std::copy(p->at, p->at + Lattice::NS, end);
      // The row of a single micro element stays in its order: it is a row of the element matrix.
      if (last - first > 1) {
        std::sort(begin, end);
        end = std::unique(begin, end);
      }
      neighbor_ptr[k + 1] = (int)(end - neighbor);
      for (Part *p = first; p < last; ++p) {
        for (int b = 0; b < Lattice::NS; ++b) p->at[b] = (int)(std::find(begin, end, p->at[b]) - begin);
      }
      repeats[k] = k > 0 && last - first > 1 && last - first == first - (part + part_ptr[k - 1]) &&
                   std::equal(first, last, part + part_ptr[k - 1]);
    }
  }

  ~MacroRows() {
    std::free(part_ptr);
    std::free(neighbor_ptr);
    std::free(neighbor);
    std::free(part);
    std::free(repeats);
  }

  MacroRows(const MacroRows &) = delete;
  MacroRows &operator=(const MacroRows &) = delete;

  SFEM_INLINE int n_neighbors(const int k) const { return neighbor_ptr[k + 1] - neighbor_ptr[k]; }
  SFEM_INLINE int neighbor_of(const int k, const int j) const { return neighbor[neighbor_ptr[k] + j]; }

  // The row of node k, its blocks one after the other: of the element matrices of the shapes, or their sum.
  template <int BLOCK, typename s_t>
  SFEM_INLINE const s_t *row(const int k, const s_t *const RSTR matrices, s_t *const sum, const bool has_last) const {
    static constexpr int ROW = Lattice::NS * BLOCK;
    const Part *const first = part + part_ptr[k], *const last = part + part_ptr[k + 1];
    if (last - first == 1) return &matrices[(first->shape * Lattice::NS + first->corner) * ROW];
    if (repeats[k] && has_last) return sum;
    std::fill(sum, sum + n_neighbors(k) * BLOCK, s_t(0));
    for (const Part *p = first; p < last; ++p) {
      const s_t *const RSTR from = &matrices[(p->shape * Lattice::NS + p->corner) * ROW];
      for (int b = 0; b < Lattice::NS; ++b) {
        s_t *const RSTR to = &sum[p->at[b] * BLOCK];
        for (int i = 0; i < BLOCK; ++i) to[i] += from[b * BLOCK + i];
      }
    }
    return sum;
  }

 private:
  template <typename T>
  static T *alloc(const int n) {
    return (T *)std::malloc(sizeof(T) * (size_t)std::max(n, 1));
  }

  template <typename Visit>
  static void each(const int level, Visit &&visit) {
    Lattice::shapes(level, [&](const auto shape) {
      Lattice::elements(level, shape, [&](const int *const at) { visit((int)shape, at); });
    });
  }
};

// An element's rows are those of its matrix.
template <int N>
struct MacroRows<OneElement<N>> {
  static constexpr int n_nodes = N;

  explicit MacroRows(const int) {}

  SFEM_INLINE int n_neighbors(const int) const { return N; }
  SFEM_INLINE int neighbor_of(const int, const int j) const { return j; }

  template <int BLOCK, typename s_t>
  SFEM_INLINE const s_t *row(const int k, const s_t *const RSTR matrices, s_t *const, const bool) const {
    return &matrices[k * N * BLOCK];
  }
};

// The places of the n columns in a row: those before it that are smaller.
template <typename I>
static SFEM_INLINE void find_columns(const int n, const I *const RSTR column, const int row_length, const I *const RSTR row,
                                     int *const RSTR place) {
#pragma omp simd
  for (int j = 0; j < n; ++j) place[j] = 0;
  for (int k = 0; k < row_length; ++k) {
    const I c = row[k];
#pragma omp simd
    for (int j = 0; j < n; ++j) place[j] += c < column[j];
  }
}

// The places of a row's columns by the last bits of these, in which most of them differ.
struct ColumnPlaces {
  static constexpr int N = 64;
  int place[N] = {};

  template <typename I>
  SFEM_INLINE void of(const I *const RSTR row, const int n) {
    for (int k = 0; k < n; ++k) place[row[k] & (N - 1)] = k;
  }

  template <typename I>
  SFEM_INLINE int find(const I *const RSTR row, const int n, const I column) const {
    int k = place[column & (N - 1)];
    if (k < n && row[k] == column) return k;
    k = 0;
    while (k < n && row[k] != column) ++k;
    assert(k < n);
    return k;
  }
};

// The matrix of a scalar field on a mesh of elements of constant metric, row by row: the element matrix is
// linear in the metric, and a row of it a few products. On a Grace node two to four times as fast as element by
// element with owned rows (TRI3, TET4, TET10, HEX8).
template <int NS, int N_METRIC, typename s_t, typename v_t, typename G, typename I, typename C, typename E,
          typename ElementMatrix>
static int assemble_metric_rows(
    const ptrdiff_t nnodes,
    I **const RSTR elements,
    const G *const *const RSTR metric,
    const C *const RSTR rowptr,
    const I *const RSTR colidx,
    v_t *const RSTR values,
    const C *const RSTR n2e_ptr,
    const E *const RSTR n2e_idx,
    ElementMatrix &&element_matrix) {
  s_t reference[NS][N_METRIC][NS];  // Row a of the matrix of a metric with a single entry, one
  for (int d = 0; d < N_METRIC; ++d) {
    s_t unit[N_METRIC][1] = {}, matrix[NS * NS];
    unit[d][0] = s_t(1);
    element_matrix(unit, matrix);
    for (int a = 0; a < NS; ++a) std::copy(&matrix[a * NS], &matrix[a * NS] + NS, reference[a][d]);
  }

#pragma omp parallel
  {
    int nt = 1, t = 0;
#ifdef _OPENMP
    nt = omp_get_num_threads();
    t = omp_get_thread_num();
#endif
    // Rows of as many elements for each thread
    const int64_t visits = (int64_t)n2e_ptr[nnodes] - (int64_t)n2e_ptr[0];
    const auto first_row = [&](const int thread) {
      return std::lower_bound(n2e_ptr, n2e_ptr + nnodes, C(n2e_ptr[0] + visits * thread / nt)) - n2e_ptr;
    };
    ColumnPlaces places;
    for (ptrdiff_t node = first_row(t), end = first_row(t + 1); node < end; ++node) {
      const int row_length = (int)(rowptr[node + 1] - rowptr[node]);
      if (row_length == 0) continue;
      const I *const RSTR columns = colidx + rowptr[node];
      v_t *const RSTR to = values + rowptr[node];
      places.of(columns, row_length);
      int a = 0;
      for (C k = n2e_ptr[node]; k < n2e_ptr[node + 1]; ++k) {
        const ptrdiff_t e = (ptrdiff_t)n2e_idx[k];
        // The corner that is the node; an element that has it twice comes twice, for the corner before.
        const int before = k > n2e_ptr[node] && n2e_idx[k - 1] == n2e_idx[k] ? a : NS;
        I column[NS];
        for (int b = 0; b < NS; ++b) column[b] = elements[b][e];
        for (int b = 0; b < before; ++b) a = (ptrdiff_t)column[b] == node ? b : a;

        s_t row[NS];
        const s_t g0 = s_t(metric[0][e]);
#pragma omp simd
        for (int b = 0; b < NS; ++b) row[b] = g0 * reference[a][0][b];
        for (int d = 1; d < N_METRIC; ++d) {
          const s_t g = s_t(metric[d][e]);
#pragma omp simd
          for (int b = 0; b < NS; ++b) row[b] += g * reference[a][d][b];
        }
        for (int b = 0; b < NS; ++b) to[places.find(columns, row_length, column[b])] += v_t(row[b]);
      }
    }
  }
  return SFEM_SUCCESS;
}

// element_matrix(g, k) writes the matrix k[a][b][NC][NC] of an element of geometry g[N_GEOMETRY][1].
template <typename Lattice, int NC, int N_GEOMETRY, typename s_t, typename v_t, typename G, typename I, typename C, typename E,
          typename ElementMatrix>
static int assemble_affine_bsr(
    const int level,
    const ptrdiff_t nnodes,
    I **const RSTR elements,
    const G *const *const RSTR geometry,
    const C *const RSTR rowptr,
    const I *const RSTR colidx,
    v_t *const RSTR values,
    const C *const RSTR n2e_ptr,
    const E *const RSTR n2e_idx,
    ElementMatrix &&element_matrix) {
  static constexpr int NS = Lattice::NS;
  static constexpr int BLOCK = NC * NC;
  static constexpr int ROW = NS * BLOCK;
  static constexpr bool has_metric = N_GEOMETRY == 3 || N_GEOMETRY == 6;
  if constexpr (NC == 1 && has_metric && std::is_same_v<Lattice, OneElement<NS>>) {
    return assemble_metric_rows<NS, N_GEOMETRY, s_t, v_t>(nnodes, elements, geometry, rowptr, colidx, values, n2e_ptr,
                                                         n2e_idx, element_matrix);
  }
  const MacroRows<Lattice> rows(level);

  owner_computes(rows.n_nodes, nnodes, elements, rowptr, n2e_ptr, n2e_idx, [&](const ptrdiff_t e, const auto &owned) {
    s_t of_macro[N_GEOMETRY][1];
    for (int d = 0; d < N_GEOMETRY; ++d) of_macro[d][0] = s_t(geometry[d][e]);
    s_t matrices[Lattice::N_SHAPES * NS * ROW];
    Lattice::shapes(level, [&](const auto shape) {
      s_t of_other[N_GEOMETRY][1];
      element_matrix(Lattice::geometry(shape, of_macro, of_other), &matrices[(int)shape * NS * ROW]);
    });

    s_t sum[Lattice::N_NEIGHBORS * BLOCK];
    int in_hand = -1;  // The node whose row was the last one
    int place[Lattice::N_NEIGHBORS];
    int n_placed = 0;
    for (int k = 0; k < rows.n_nodes; ++k) {
      const ptrdiff_t node = (ptrdiff_t)elements[k][e];
      const C begin = rowptr[node];
      const int row_length = (int)(rowptr[node + 1] - begin);
      if (row_length == 0 || !owned(node)) continue;

      const int n = rows.n_neighbors(k);
      const s_t *const row = rows.template row<BLOCK>(k, matrices, sum, in_hand == k - 1);
      in_hand = k;

      I column[Lattice::N_NEIGHBORS];
      for (int j = 0; j < n; ++j) column[j] = elements[rows.neighbor_of(k, j)][e];
      const I *const RSTR columns = colidx + begin;
      // Where the last row had them, as in the rows of nodes numbered one after the other.
      bool found = n == n_placed;
      for (int j = 0; found && j < n; ++j) found = place[j] < row_length && columns[place[j]] == column[j];
      if (!found) find_columns(n, column, row_length, columns, place);
      n_placed = n;
      for (int j = 0; j < n; ++j) {
        v_t *const RSTR to = &values[((ptrdiff_t)begin + place[j]) * BLOCK];
        const s_t *const RSTR from = &row[j * BLOCK];
        for (int i = 0; i < BLOCK; ++i) to[i] += v_t(from[i]);
      }
    }
  });
  return SFEM_SUCCESS;
}

}  // namespace codegen
}  // namespace sfem
"""


def element_matrix_block_lines(plan, signature_lines, geometry_params, material_params, bind, ccode):
    """One affine element's matrix, `[a][b][NC][NC]`: the tangent pulled back once, a pair of
    components at a time, then each pair's stiffness, side by side."""
    tangent, stiffness, pairs = plan.element_matrix()
    dim, components, n_nodes = plan.element.dim, plan.flux.n_field_components, len(plan.element.nodes)
    item = current_target().work_item_index()
    place = {pair: index for index, pair in enumerate(pairs)}
    read = stiffness.reads()
    return [
        *signature_lines([*geometry_params, *material_params, "s_t *const RSTR element_matrix"]),
        '  static_assert(NS == %d, "NS does not match the element");' % n_nodes,
        *("  const s_t %s = %s;" % (symbol, ccode(bind(expression))) for symbol, expression in tangent.steps),
        "  const s_t tensor[%d][%d] = {" % (dim * dim, len(pairs)),
        *(
            "    {%s}," % ", ".join(ccode(bind(tangent.outputs[k * len(pairs) + p])) for p in range(len(pairs)))
            for k in range(dim * dim)
        ),
        "  };",
        "  s_t stiffness[NS * NS][%d];" % len(pairs),
        "  #pragma omp simd",
        "  for (int %s = 0; %s < %d; ++%s) {" % (item, item, len(pairs), item),
        *("    const s_t tensor%d = tensor[%d][%s];" % (k, k, item) for k in range(dim * dim) if "tensor%d" % k in read),
        *("    const s_t %s = %s;" % (symbol, ccode(expression)) for symbol, expression in stiffness.steps),
        *("    stiffness[%d][%s] = %s;" % (index, item, ccode(expression)) for index, expression in enumerate(stiffness.outputs)),
        "  }",
        "  for (int a = 0; a < NS; ++a) {",
        "    for (int b = 0; b < NS; ++b) {",
        "      s_t *const RSTR block = &element_matrix[(a * NS + b) * %d];" % (components * components),
        "      const s_t *const RSTR ab = stiffness[a * NS + b];",
        *("      const s_t *const RSTR ba = stiffness[b * NS + a];" for _mirrored in pairs[1:2]),
        *(
            "      block[%d] = %s[%d];" % (c * components + d, "ab" if c <= d else "ba", place[min(c, d), max(c, d)])
            for c in range(components)
            for d in range(components)
        ),
        "    }",
        "  }",
        "}",
        "",
    ]


def affine_assembly_mesh_lines(
    public_name,
    macro_name,
    public_params,
    traversal,
    components,
    geometry_streams,
    geometry_parameter,
    material_parameters,
    block_name,
    shape_order,
):
    """The entry points: a semi-structured mesh's where the element has a lattice, and the mesh's.

    `shape_order` is the place in the mesh's connectivity of each node of the block.
    """
    n_geometry = len(geometry_streams)
    lines = [
        "namespace sfem {",
        "namespace codegen {",
        "",
        "template <typename Lattice, typename s_t, typename v_t>",
        "static int %s_impl(" % macro_name,
        "    const int level,",
        "    const ptrdiff_t,",
        "    const ptrdiff_t nnodes,",
        "    idx_t **const RSTR elements,",
        "    const geom_t *const *const RSTR %s," % geometry_parameter,
        *("    const s_t %s," % name for name in material_parameters),
        "    const count_t *const RSTR rowptr,",
        "    const idx_t *const RSTR colidx,",
        "    v_t *const RSTR values,",
        "    const count_t *const RSTR n2e_ptr,",
        "    const element_idx_t *const RSTR n2e_idx) {",
        "  return assemble_affine_bsr<Lattice, %d, %d, s_t, v_t>(" % (components, n_geometry),
        "      level, nnodes, elements, %s, rowptr, colidx, values, n2e_ptr, n2e_idx," % geometry_parameter,
        "      [&](const s_t (&g)[%d][1], s_t *const RSTR element_matrix) {" % n_geometry,
        "        %s<s_t, Lattice::NS>(%s);"
        % (
            block_name,
            ", ".join([*("g[%d][0]" % d for d in range(n_geometry)), *material_parameters, "element_matrix"]),
        ),
        "      });",
        "}",
        "",
        "}  // namespace codegen",
        "}  // namespace sfem",
        "",
    ]
    macro_params = [
        "const int level",
        "const ptrdiff_t nelements",
        "const ptrdiff_t nnodes",
        "idx_t **const RSTR macro_elements",
        "const geom_t *const *const RSTR %s" % geometry_parameter,
        *public_params[3 + n_geometry :],
    ]
    matrix = "rowptr, colidx, (%s *)values, n2e_ptr, n2e_idx"

    def call(lattice, level, elements, geometry):
        return lambda scalar_type, _arguments, values_type: [
            *permuted_lines[elements],
            *geometry_lines[geometry],
            "  return sfem::codegen::%s_impl<sfem::codegen::%s, %s, %s>(%s);"
            % (
                macro_name,
                lattice,
                scalar_type,
                values_type,
                ", ".join([level, "nelements", "nnodes", elements, geometry, *material_parameters, matrix % values_type]),
            ),
        ]

    permuted_lines = {
        "macro_elements": [],
        "elements": [],
        "ordered": ["  idx_t *ordered[%d] = {%s};" % (len(shape_order), ", ".join("elements[%d]" % s for s in shape_order))],
    }
    geometry_lines = {
        geometry_parameter: [],
        "geometry": [
            "  const geom_t *geometry[%d] = {%s};"
            % (n_geometry, ", ".join(abi_geometry_name(stream) for stream in geometry_streams))
        ],
    }
    ordered = "elements" if tuple(shape_order) == tuple(range(len(shape_order))) else "ordered"
    for name, params, *walk in [
        *(
            (macro_name, macro_params, traversal.lattice, "level", "macro_elements", geometry_parameter)
            for _lattice in range(int(traversal.is_lattice))
        ),
        (public_name, public_params, "OneElement<%d>" % len(shape_order), "1", ordered, "geometry"),
    ]:
        lines.extend(
            runtime_typed_entry_point_lines(
                name, params, call(*walk), parameter_lines=parameter_list_lines
            )
        )
    return lines
