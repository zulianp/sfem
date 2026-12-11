#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF2'
usage:
  run.sh [output-dir] [key=value ...]

Runs the elasticity playground on case.yaml: the twisting sheet folding onto itself, self-contact with
friction by the augmented Lagrangian (contact.backend: al_self). Makes the sheet's mesh first
(make_mesh.py; N cells per side, default 200) unless <output-dir>/mesh_<N> exists.
Every key=value is passed on as --set key=value.

It writes:

  <output-dir>/run.log               the playground's log
  <output-dir>/history.csv           every step: the AL outer and Newton iterations, pairs, penalty, distance
  <output-dir>/out, mesh             displacement frames every 1/30 s (FieldExport)
  <output-dir>/checkpoint            hourly checkpoints; restart with: run.sh <output-dir> restart=<output-dir>/checkpoint

Defaults: output-dir workflows/twist/output

Examples:
  N=25 run.sh out time.t_end=6                     a coarse sheet, the first turn and a half
  run.sh out contact.al_self.linear.storage=qbsr16 the material's tangent quantized (f16)
  run.sh out contact.al_self.friction=0            frictionless

Useful environment:
  N                     cells per side (default 200: 80'802 nodes, 240'000 tets)
  SFEM_BUILD_DIR        build directory, default: build64
  SFEM_SKIP_BUILD       set to 1 to skip building
EOF2
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." >/dev/null 2>&1 && pwd -P)"
WORKFLOW_DIR="$ROOT_DIR/workflows/twist"
BUILD_DIR="${SFEM_BUILD_DIR:-$ROOT_DIR/build64}"
N="${N:-200}"
EXE="$BUILD_DIR/playground"

OUTPUT_DIR="${1:-$WORKFLOW_DIR/output}"
mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR="$(cd -- "$OUTPUT_DIR" && pwd -P)"
shift $(($# > 1 ? 1 : $#))
SETS=()
for kv in "$@"; do
    SETS+=(--set "$kv")
done

if [[ "${SFEM_SKIP_BUILD:-0}" != "1" ]]; then
    cmake --build "$BUILD_DIR" --target playground
fi
if [[ ! -x "$EXE" ]]; then
    echo "missing executable: $EXE (needs SFEM_ENABLE_RYAML, SFEM_ENABLE_SCCD, SFEM_ENABLE_CHOLMOD)" >&2
    exit 1
fi

MESH="$OUTPUT_DIR/mesh_$N"
[[ -e "$MESH/meta.yaml" ]] || python3 "$WORKFLOW_DIR/make_mesh.py" "$N" "$MESH"

start=$(date +%s)
"$EXE" "$WORKFLOW_DIR/case.yaml" --set "mesh.path=$MESH" --set "output.path=$OUTPUT_DIR" \
    --set "output.history_csv=$OUTPUT_DIR/history.csv" --set "output.checkpoint.path=$OUTPUT_DIR/checkpoint" \
    ${SETS[@]+"${SETS[@]}"} > "$OUTPUT_DIR/run.log" 2>&1 || {
    rc=$?
    tail -5 "$OUTPUT_DIR/run.log" >&2
    [[ $rc -eq 3 ]] && { echo "stopped for a restart (checkpoint in $OUTPUT_DIR/checkpoint)" >&2; exit 3; }
    echo "playground failed (log: $OUTPUT_DIR/run.log)" >&2
    exit 1
}
end=$(date +%s)
echo "Ran the playground in $((end - start)) s (log: $OUTPUT_DIR/run.log)"
