#!/usr/bin/env python3
"""The twisting sheet's mesh: L x L in the y-z plane, tau thick along x, 1 x n x n hexahedral cells, each cut into 6
tetrahedra along its main diagonal (Kuhn), so the cut conforms across cells.

  make_mesh.py <n> <folder> [L] [tau]

Writes an smesh raw mesh (meta.yaml, x/y/z.float32, i0..i3.int32), TET4, positively oriented, x in [-tau/2, tau/2]
and y, z in [-L/2, L/2]. The faces y = -L/2 and y = +L/2 are the clamped ones (case.yaml: plane sidesets).
"""
import itertools
import os
import sys

import numpy as np


def sheet(n, L=1.0, tau=0.01):
    nx, ny, nz = 1, n, n
    x = np.linspace(-tau / 2, tau / 2, nx + 1)
    y = np.linspace(-L / 2, L / 2, ny + 1)
    z = np.linspace(-L / 2, L / 2, nz + 1)
    Z, Y, X = np.meshgrid(z, y, x, indexing='ij')  # node (i, j, k) at index (k (ny + 1) + j) (nx + 1) + i
    P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)

    def node(i, j, k):
        return (k * (ny + 1) + j) * (nx + 1) + i

    i, j, k = (a.ravel() for a in np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing='ij'))
    # Kuhn: from corner 000 to 111 through one corner per permutation of the axes
    cells = []
    for perm in itertools.permutations(range(3)):
        path = [np.zeros(3, int)]
        for a in perm:
            step = path[-1].copy()
            step[a] = 1
            path.append(step)
        cells.append(np.stack([node(i + p[0], j + p[1], k + p[2]) for p in path], 1))
    C = np.concatenate(cells, 0)

    D = np.stack([P[C[:, m]] - P[C[:, 0]] for m in (1, 2, 3)], 2)
    neg = np.linalg.det(D) < 0
    C[neg, 0], C[neg, 1] = C[neg, 1].copy(), C[neg, 0].copy()
    return P, C


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    n, folder = int(sys.argv[1]), sys.argv[2]
    L = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    tau = float(sys.argv[4]) if len(sys.argv) > 4 else 0.01
    P, C = sheet(n, L, tau)
    os.makedirs(folder, exist_ok=True)
    for d, c in enumerate('xyz'):
        P[:, d].astype(np.float32).tofile(os.path.join(folder, c + '.float32'))
    for m in range(4):
        C[:, m].astype(np.int32).tofile(os.path.join(folder, 'i%d.int32' % m))
    with open(os.path.join(folder, 'meta.yaml'), 'w') as f:
        f.write('# smesh mesh meta file (workflows/twist/make_mesh.py %d)\n' % n)
        f.write('spatial_dimension: 3\nelem_num_nodes: 4\nelement_type: TET4\nn_elements: %d\nn_nodes: %d\n' % (len(C), len(P)))
        f.write('elements:\n' + ''.join('- i%d: i%d.int32\n' % (m, m) for m in range(4)))
        f.write('points:\n' + ''.join('- %s: %s.float32\n' % (c, c) for c in 'xyz'))
        f.write('rpath: true\n')
    print(folder, 'nodes', len(P), 'tets', len(C))


if __name__ == '__main__':
    main()
