#!/usr/bin/env python3
"""One of NeDO's two volumetric beams (examples/configs/beam-*.yaml of github.com/zhojyu/nedo) as an SFEM mesh.

    nedo_beam.py <plan.yaml> <mesh folder>      (PYTHONPATH: external/smesh/python/smesh)

The same nodes and tetrahedra in the same order as examples/scenes.py builds; blocks `band0`, `band1`: the two
materials, alternating along the beam.
"""
import sys

import numpy as np
import yaml
from common.raw_io import Block, RawMesh, write_raw_mesh

plan = yaml.safe_load(open(sys.argv[1]))
scene = plan["scene"]
(nx, ny, nz), h = scene["cells"], scene["cell_size"]
node = lambda c: (c[0] * (ny + 1) + c[1]) * (nz + 1) + c[2]
points = np.array([(i, j, k) for i in range(nx + 1) for j in range(ny + 1) for k in range(nz + 1)], float) * h
tets = []
for order in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
    for cell in np.ndindex(nx, ny, nz):
        corner = list(cell)
        tet = [node(corner)]
        for axis in order:
            corner[axis] += 1
            tet.append(node(corner))
        tets.append(tet)
tets = np.array(tets)
flip = np.linalg.det(points[tets[:, 1:]] - points[tets[:, :1]]) < 0
tets[flip] = tets[flip][:, [0, 2, 1, 3]]
band = np.floor(points[tets, 0].mean(1) / (nx * h / scene["bands"])).astype(int) % 2
if scene["vertical"]:
    points = points[:, [1, 0, 2]] * [1, -1, 1]
write_raw_mesh(sys.argv[2], RawMesh(points=points.T, blocks=[Block(f"band{b}", "TET4", tets[band == b]) for b in (0, 1)]))
