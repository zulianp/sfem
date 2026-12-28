# Operator performance

Rates of the generated operators, recorded so that a change that slows one down is seen.

| File | What it is |
| --- | --- |
| `gh200.csv` | the recorded rates, one row per element, geometry, layout, operator and function |
| `handwritten_vs_generated.csv` | the comparison that retired the handwritten operators, one row for each of their functions |
| `cases.py` | the runs, as settings of `drivers/bench/bench_operators.exe.cpp` |
| `bench.sbatch` | runs them on one node of GH200, about 20 minutes |
| `check.py` | compares a new file with a recorded one |

```sh
SFEM_BUILD=<build folder> OUT=<new folder> sbatch bench.sbatch
python3 check.py gh200.csv <new folder>/operators.csv
```

`check.py` fails on a row more than 5 % slower and on a row that is missing. Repeated runs of one build differ by
2 to 3 % on most rows; repeat the run before looking for a cause. After an intended change, replace `gh200.csv` in the
same commit.

Columns: `commit` the build, `mdof_per_s` million unknowns per second of one call, `seconds_median` over `rounds`,
`difference` the relative difference of the result to that of the first operator of the run (-1 for that one). `geometry` is
`affine` (one Jacobian per element) or `isoparametric`; TET4 and TRI3 are always affine. `level` is the refinement of a
semi-structured mesh's elements, 1 for a plain mesh.

`stored_update_<store>_<encoding>` and `stored_apply_<store>_<encoding>` are the set-up and the product of a stored
tangent, in the formats of `linear.inexact`.

## Handwritten against generated

Each row of `handwritten_vs_generated.csv` has the fastest generated operator of the same layout class, standard or packed.
The handwritten Neo-Hookean tangents, averaged over the element, are compared with the stored tangent that is the fastest
for one set-up and 30 products (`update+30*apply`). The generated operators are slower in two places:

- TRI6 Laplace, 0.30 to 0.82 of the rate: the handwritten one took the edges for straight.
- The averaged Neo-Hookean tangent on semi-structured HEX8, 0.86, 0.63 and 0.45 at levels 2, 4 and 8: it stored one
  tangent per element, the formats that replace it store those of all quadrature points.

The results agree to the precision of the geometry (float32), which shows as up to 8e-5 in the gradient of the smooth state,
a sum that nearly cancels, but for the tangents, which the handwritten operators averaged
and the stored formats round, and the energy of the Neo-Hookean TET10, which the handwritten operator integrated with 35
points and the generated one integrates with 11: 2e-8 on the smooth state, 0.8 % along the search direction of `value_steps`,
which changes from node to node.
