#!/bin/bash
#SBATCH --job-name=operator-performance
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=00:29:00
#SBATCH --uenv=prgenv-gnu/24.11:v2
#SBATCH --view=default
# The rates of the operators on a node of four GH200: the runs of cases.py, one per socket with 72 threads or one
# per GPU, all in <OUT>/operators.csv, which check.py compares with the recorded gh200.csv.  A run that fails or is
# left out for lack of time is named at the end, and the job's exit status is 1.
#   SFEM_BUILD=<build folder> [OUT=<new folder>] [SPACES="host device"] [COMMIT=<of the build>] sbatch bench.sbatch
set -u
HERE=${SLURM_SUBMIT_DIR:-$(dirname "$0")}
OUT=$(realpath -m "${OUT:-$HERE/run_${SLURM_JOB_ID:-local}}")
[ -x "${SFEM_BUILD:?a build folder}/bench_operators" ] || { echo "no bench_operators in $SFEM_BUILD"; exit 1; }
[ -e "$OUT" ] && { echo "$OUT exists; give a new OUT"; exit 1; }
mkdir -p "$OUT"
export SFEM_BENCH_MACHINE=${MACHINE:-GH200} SFEM_BENCH_COMMIT=${COMMIT:-$(git -C "$HERE" rev-parse --short HEAD)}
export OMP_NUM_THREADS=72 OMP_PROC_BIND=true
LAST=$((${MINUTES:-25} * 60))  # no run starts after this

worker() {  # <socket> <space>: the runs nobody has taken yet
  local i=0 line
  while IFS= read -r line <&3; do
    i=$((i + 1))
    mkdir "$OUT/$2.$i" 2> /dev/null || continue
    [ "$SECONDS" -lt "$LAST" ] || { echo "left out: $line" >> "$OUT/missing"; continue; }
    IFS=';' read -ra settings <<< "$line"
    env "${settings[@]}" CUDA_VISIBLE_DEVICES="$1" SFEM_BENCH_CSV="$OUT/$2.$i/rows.csv" \
      numactl --physcpubind=$((72 * $1))-$((72 * $1 + 71)) --membind="$1" \
      "$SFEM_BUILD/bench_operators" > "$OUT/$2.$i/log" 2>&1 < /dev/null || echo "failed ($OUT/$2.$i/log): $line" >> "$OUT/missing"
  done 3< "$OUT/$2.cases"
}

for space in ${SPACES:-host device}; do
  python3 "$HERE/cases.py" "$space" > "$OUT/$space.cases"
  for socket in 0 1 2 3; do worker "$socket" "$space" & done
  wait
done
awk 'FNR > 1 || !header++' "$OUT"/*/rows.csv > "$OUT/operators.csv"
echo "$(($(wc -l < "$OUT/operators.csv") - 1)) rows in $OUT/operators.csv"
[ ! -e "$OUT/missing" ] || { cat "$OUT/missing"; exit 1; }
