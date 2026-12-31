# Operator performance

Rates of the generated operators, recorded so that a change that slows one down is seen.

| File | What it is |
| --- | --- |
| `gh200.csv` | the recorded rates, one row per element, geometry, layout, operator and function |
| `handwritten_vs_generated.csv` | the comparison that retired the handwritten operators, one row for each of their functions |
| `cases.py` | the runs, as settings of `drivers/bench/bench_operators.exe.cpp` |
| `bench.sbatch` | runs them on one node of GH200, about 8 minutes |
| `check.py` | compares new runs with the recorded ones |
| `record.py` | merges runs of one build into a file to record |

```sh
SFEM_BUILD=<build folder> OUT=<new folder> sbatch bench.sbatch
python3 check.py gh200.csv <new folder>/operators.csv
```

`check.py` fails on a row that is missing and on a row more than 5 % slower than its slowest recorded run, where an
outlier counts as 1.25 of the median. Two runs of one build agree within 5 % on 99 % of the device's rows and on 84 to
89 % of the host's. One run fails on 1 to 2 % of the rows without any change, so a row that fails counts only if it
fails again: give `check.py` the files of both runs, it takes the better of each row (1 to 7 rows of 1500 are left).
It also fails on a stored tangent whose `difference` grew by more than a fifth.
After an intended change, record four runs in the same commit:

```sh
python3 record.py <folder 1>/operators.csv <folder 2>/operators.csv ... > gh200.csv
```

Columns: `commit` the build, `mdof_per_s` million unknowns per second of one call, `seconds_median` over `rounds` and
then over `runs`, `seconds_slowest_run` the slowest of these, `difference` the relative difference of the result to
that of the first operator of the run (-1 for that one). `geometry` is `affine` (one Jacobian per element) or
`isoparametric`; TET4 and TRI3 are always affine. `level` is the refinement of a semi-structured mesh's elements, 1 for
a plain mesh.

`stored_update_<store>_<encoding>` and `stored_apply_<store>_<encoding>` are the set-up and the product of a stored
tangent, in the formats of `linear.inexact`.

## Handwritten against generated

Each row of `handwritten_vs_generated.csv` has the fastest generated operator of the same layout class, standard or
packed. The handwritten Neo-Hookean tangents, averaged over the element, are compared with the stored tangent that is
the fastest for one set-up and 30 products (`update+30*apply`); the set-up alone is slower on TET4 and HEX8 (0.32 to
0.98 of the rate). The generated operators are slower in two places:

- TRI6 Laplace, 0.30 to 0.82 of the rate: the handwritten one took the edges for straight.
- The averaged Neo-Hookean tangent on semi-structured HEX8, 0.86, 0.63 and 0.45 at levels 2, 4 and 8: it stored one
  tangent per element, the formats that replace it store those of all quadrature points.

The results agree to the precision of the geometry (float32). In the gradient of the smooth state, a sum that nearly
cancels, that shows as up to 8e-5. Two differences are not rounding:

- The Neo-Hookean tangents, which the handwritten operators averaged and the stored formats round.
- The quadrature of the Neo-Hookean TET10: 35 points in the handwritten energy, gradient and matrix, 11 (degree 4) in the
  generated ones. Energy and gradient of the smooth state converge to each other with the mesh; the energy along the search
  direction of `value_steps`, which changes from node to node, differs by 0.6 to 0.8 %. Of the rates of these rows, a
  factor 3.2 is the number of points.
