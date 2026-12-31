#pragma once

#include "kernel_math.cuh"
#include "macro_walk.cuh"

namespace sfem {
namespace codegen {

// K is an element whose matrix has a closed form:
//
//   K::NS, K::NC, K::NG   its nodes, the components of the field and the numbers of its geometry;
//   integrals(a, b)       the numbers of the reference element a pair of nodes has;
//   entry(g, of_pair, w)  the pair's block, by rows, from those and the geometry g.

// The entries of a matrix of blocks of N numbers.
template <typename v_t, int N>
struct MatrixBlocks {
  v_t *values;

  template <typename s_t>
  __device__ __forceinline__ void add(const count_t block, const int c, const s_t x) const {
    atomicAdd(values + (ptrdiff_t)block * N + c, v_t(x));
  }
};

template <class K>
using BlockScatter = WarpScatter<typename K::scalar, K::NC * K::NC, count_t>;

// Whether the element's matrix is formed by the rows of its nodes.
template <class K>
__host__ __device__ constexpr bool by_node_rows() {
  return K::NS == 8 && K::NC == 3;
}

// The elements of a block, a thread per element and node.
constexpr int NODE_ROWS_ELEMENTS = 8;

template <class K, typename v_t>
__global__ void __launch_bounds__(NODE_ROWS_ELEMENTS *K::NS) node_rows_kernel(
    const K kernel,
    const ptrdiff_t nelements,
    const count_t *const RSTR rowptr,
    const idx_t *const RSTR colidx,
    v_t *const RSTR values) {
  using s_t = typename K::scalar;
  static constexpr int NS = K::NS, NN = K::NC * K::NC, NG = K::NG, NE = NODE_ROWS_ELEMENTS, LOADS = 9;
  __shared__ s_t numbers[NS][NE][NS][NN];  // of the pair (a, b) of an element: [a][element][b]
  __shared__ count_t blocks[NS][NE][NS];   // its place in the matrix, negative where the row is another process's
  __shared__ idx_t nodes[NE][NS];
  static_assert(sizeof(numbers) + sizeof(blocks) + sizeof(nodes) <= 47 * 1024, "a block has 48 KB of shared memory, 1 KB of it reserved");
  const int of_block = threadIdx.x % NE, a = threadIdx.x / NE;
  const ptrdiff_t first = (ptrdiff_t)blockIdx.x * NE, e = first + of_block;
  if (e < nelements) nodes[of_block][a] = kernel.elements[K::place(a)][e];
  __syncthreads();
  if (e < nelements) {
    count_t block[NS];
#pragma unroll
    for (int b = 0; b < NS; ++b) block[b] = -1;
    // The loads go out in groups and wait together.
    const count_t end = rowptr[nodes[of_block][a] + 1];
    for (count_t k = rowptr[nodes[of_block][a]]; k < end; k += LOADS) {
      idx_t column[LOADS];
#pragma unroll
      for (int i = 0; i < LOADS; ++i) column[i] = k + i < end ? colidx[k + i] : idx_t(-1);
#pragma unroll
      for (int b = 0; b < NS; ++b) {
#pragma unroll
        for (int i = 0; i < LOADS; ++i) block[b] = column[i] == nodes[of_block][b] ? k + i : block[b];
      }
    }
    s_t g[NG];
#pragma unroll
    for (int k = 0; k < NG; ++k) g[k] = s_t(kernel.geometries[k][e]);
    for (int b = 0; b < NS; ++b) {
      s_t w[NN];
      kernel.entry(g, K::integrals(a, b), w);
      blocks[a][of_block][b] = block[b];
#pragma unroll
      for (int c = 0; c < NN; ++c) numbers[a][of_block][b][c] = w[c];
    }
  }
  __syncthreads();
  // The threads take the numbers of row a of the elements in the order of their places in memory.
  static constexpr int THREADS = NE * NS, ROW = NE * NS * NN;
#pragma unroll
  for (int from = 0; from < ROW; from += THREADS) {
    const int number = from + threadIdx.x, c = number % NN, b = number / NN % NS, l = number / (NN * NS);
    if (first + l >= nelements) continue;
    for (int row = 0; row < NS; ++row) {
      const count_t block = blocks[row][l][b];
      if (block >= 0) atomicAdd(&values[(ptrdiff_t)block * NN + c], v_t(numbers[row][l][b][c]));
    }
  }
}

// MACRO: of a mesh of macro hexahedra of a level, whose nodes are numbered along x, then y, then z.  A warp takes the
// same micro element of one macro element after the other, whose places in memory follow one another.
template <class K, bool MACRO, typename v_t>
__global__ void pairs_kernel(
    const K kernel,
    const ptrdiff_t nelements,
    const int level,
    const count_t *const RSTR rowptr,
    const idx_t *const RSTR colidx,
    v_t *const RSTR values) {
  using s_t = typename K::scalar;
  static constexpr int NS = K::NS, NC = K::NC, NG = K::NG;
  extern __shared__ __align__(8) char shared[];
  const BlockScatter<K> scatter(reinterpret_cast<s_t *>(shared));
  const MatrixBlocks<v_t, NC * NC> matrix{values};
  const ptrdiff_t number = (ptrdiff_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int cell = MACRO ? (int)(number / nelements) : 0;
  const ptrdiff_t e = number - cell * nelements;
  const bool on = MACRO ? cell < level * level * level : e < nelements;
  idx_t nodes[NS];
  s_t g[NG];
  if (on) {
    const int row = level + 1, x = cell % level, y = cell / level % level, z = cell / (level * level);
#pragma unroll
    for (int k = 0; k < NS; ++k) {
      nodes[k] = kernel.elements[MACRO ? x + (k & 1) + row * (y + (k >> 1 & 1) + row * (z + (k >> 2))) : K::place(k)][e];
    }
#pragma unroll
    for (int k = 0; k < NG; ++k) g[k] = s_t(kernel.geometries[k][e]);
  }
  for (int a = 0; a < NS; ++a) {
    count_t block[NS];
#pragma unroll
    for (int b = 0; b < NS; ++b) block[b] = -1;  // of a node whose row is another process's
    if (on) {
      const count_t end = rowptr[nodes[a] + 1];
      for (count_t k = rowptr[nodes[a]]; k < end; ++k) {
        const idx_t column = colidx[k];
#pragma unroll
        for (int b = 0; b < NS; ++b) block[b] = column == nodes[b] ? k : block[b];
      }
    }
    for (int b = 0; b < NS; ++b) {
      s_t w[NC * NC];
      if (on) kernel.entry(g, K::integrals(a, b), w);
      scatter.add(matrix, block[b], w);
    }
  }
}

// The rows of a mesh of macro tetrahedra, a thread per node of a macro element: a pair's integrals are sums over the
// micro elements that have both nodes, the same for all nodes of a class (`TetrahedronRows`).
template <class K, typename v_t>
__global__ void lattice_rows_kernel(
    const K kernel,
    const ptrdiff_t nelements,
    const int level,
    const count_t *const RSTR rowptr,
    const idx_t *const RSTR colidx,
    v_t *const RSTR values) {
  using s_t = typename K::scalar;
  using C = Columns<MacroTetrahedron>;
  using Rows = TetrahedronRows<false>;
  static constexpr __constant__ typename Rows::Table table = Rows::table();
  static constexpr __constant__ typename Rows::template Integrals<s_t> integrals = Rows::template integrals<s_t>();
  static constexpr int NC = K::NC, NG = K::NG, N = Rows::N_NEIGHBORS;
  extern __shared__ __align__(8) char shared[];
  const BlockScatter<K> scatter(reinterpret_cast<s_t *>(shared));
  const MatrixBlocks<v_t, NC * NC> matrix{values};
  const ptrdiff_t number = (ptrdiff_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int i = (int)(number / nelements);
  const ptrdiff_t e = number - i * nelements;
  const bool on = i < C::n_nodes(level);
  static constexpr bool ONE = NC == 1;  // number of an entry: its additions are not a warp's together
  int x = 0, y = 0, z = 0, of_class = 0, n = 0;
  count_t begin = 0, end = 0;
  s_t g[NG];
  if (on) {
    C::position(level, i, x, y, z);
    of_class = C::class_of(level, x, y, z);
    n = table.n_present[of_class];
    const idx_t node = kernel.elements[i][e];
    begin = rowptr[node];
    end = rowptr[node + 1];
#pragma unroll
    for (int k = 0; k < NG; ++k) g[k] = s_t(kernel.geometries[k][e]);
  }
  // One neighbor after the other, each looking for its column: what a thread keeps is an entry, not the row's.
#pragma unroll 1
  for (int j = 0; j < (ONE ? n : N); ++j) {
    count_t block = -1;  // of no neighbor, or of a row that is another process's
    s_t w[NC * NC];
    if (j < n) {
      const int d = table.present[of_class][j];
      const idx_t neighbor = kernel.elements[C::node(level, x + table.step[d][0], y + table.step[d][1], z + table.step[d][2])][e];
      for (count_t k = begin; k < end; ++k) {
        if (colidx[k] == neighbor) {
          block = k;
          break;
        }
      }
      const int id = (table.of_node[of_class][d / 8] >> (8 * (d % 8))) & 255;
      kernel.entry(g, integrals.of[id], w);
    }
    scatter.add(matrix, block, w);
  }
}

template <class K>
constexpr std::size_t scatter_bytes(const int threads) {
  return (std::size_t)threads * BlockScatter<K>::per_thread() * sizeof(typename K::scalar);
}

template <class K, typename v_t>
void assemble_pairs(const K &kernel, const ptrdiff_t nelements, const count_t *const rowptr, const idx_t *const colidx, v_t *const values, cudaStream_t stream) {
  static constexpr int THREADS = 128;
  if (nelements <= 0) return;
  if constexpr (by_node_rows<K>()) {
    static constexpr int NE = NODE_ROWS_ELEMENTS;
    node_rows_kernel<K, v_t><<<(unsigned)((nelements + NE - 1) / NE), NE * K::NS, 0, stream>>>(kernel, nelements, rowptr, colidx, values);
  } else {
    pairs_kernel<K, false, v_t><<<(unsigned)((nelements + THREADS - 1) / THREADS), THREADS, scatter_bytes<K>(THREADS), stream>>>(
        kernel, nelements, 1, rowptr, colidx, values);
  }
}

// The same of a mesh of macro elements.
template <class Lattice, class K, typename v_t>
void assemble_lattice(const K &kernel, const ptrdiff_t nelements, const int level, const count_t *const rowptr, const idx_t *const colidx, v_t *const values, cudaStream_t stream) {
  static constexpr int THREADS = 128;
  if (nelements <= 0) return;
  if constexpr (std::is_same<Lattice, MacroTetrahedron>::value) {
    const ptrdiff_t n = nelements * Columns<Lattice>::n_nodes(level);
    lattice_rows_kernel<K, v_t><<<(unsigned)((n + THREADS - 1) / THREADS), THREADS, scatter_bytes<K>(THREADS), stream>>>(
        kernel, nelements, level, rowptr, colidx, values);
  } else {
    const ptrdiff_t n = nelements * level * level * level;
    pairs_kernel<K, true, v_t><<<(unsigned)((n + THREADS - 1) / THREADS), THREADS, scatter_bytes<K>(THREADS), stream>>>(
        kernel, nelements, level, rowptr, colidx, values);
  }
}

}  // namespace codegen
}  // namespace sfem
