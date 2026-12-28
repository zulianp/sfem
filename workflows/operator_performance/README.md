# Operator performance

Rates of the generated operators, recorded so that a change that slows one down is seen.

| File | What it is |
| --- | --- |
| `gh200.csv` | the recorded rates, one row per element, geometry, layout, operator and function |
| `handwritten_vs_generated.csv` | the comparison that retired the handwritten operators |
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
`difference` the largest relative difference to the first operator of the run (-1 for that one). `geometry` is
`affine` (one Jacobian per element) or `isoparametric`; TET4 and TRI3 are always affine. `level` is the refinement of a
semi-structured mesh's elements, 1 for a plain mesh.
