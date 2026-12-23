#!/bin/bash
#SBATCH --job-name=tangent9
#SBATCH --account=c40
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --output=/ritom/scratch/cscs/zulianp/sfem-prony-md/runs/tangent9_%j.out
#SBATCH --uenv=prgenv-gnu/24.11:v2
#SBATCH --view=default
# The tangent x Prony history campaign of the LDP paper: simulation 2 of a pump (four strokes, BDF2,
# tangent projection on failure), one H100 with 72 cores per run, four at once. Submit with the
# partition and time the element needs (FF200 TET4: debug; TET10: normal, --time=00:50:00):
#   [PUMP=LDP24A|FF200] ELEMENT=TET4|TET10 RUNS="<run> ..." [SNAP="t0, t1, ..."] [SNAP_RUNS="<run> ..."]
# PUMP: LDP24A (the default; ldp_cases/LDP24A_r100, its containment s1_s0 and s1_p2, LDP24A/sim1.sbatch)
# or FF200 (ldp_cases/FF200_ExodusMesh, prony3_sim1 and p2_sim1). TET10 reads db/solid_p2.
# A run is <tangent>__<history>[_p<P>][_plain][_s32]_<repeat>, its folder
# $CASE/<PREFIX>_<run>, PREFIX la_{s0|p2} (LDP24A) or tp9_{s0|p2} (FF200):
#   tangent  bsr64, bsr32 (BSR f64/f32), qbsr16 (stored: bsr f16, rows layout), em32, em16, em8p
#            (element_matrix f32/f16/i8pair), pt32, pt16, pt8md (points f32/f16/i8md); -np: the
#            tangent projection off
#   history  full, float32, float16, int16_scaled, int8_scaled, float16_md, int8_md, qblock5, qblock6,
#            qblock7 (quant_block at history_tolerance 1e-5, 1e-6, 1e-7), qbudget<E> (quant_block with
#            each term's step from an error budget of E Pa, history_error_budget, to the run's end,
#            and q7's tolerance for the terms it does not set; p for the point: qbudget0p3 is
#            0.3 Pa; needs _sr); _p<P>
#            elements per mean (TET4), _plain no remainder form, _sr stochastic rounding (integer
#            formats), _s32 float32 stress slots
# SNAP_RUNS also write the history at the times SNAP (output.history_snapshots). EXTRA: further
# options for every run (a smoke run: EXTRA="--set time.t_end=3e-4"). PREFIX names the folders
# instead of tp9_{s0|p2}, PLAYGROUND another build's binary (an A/B gate, qp_window.sbatch). NO_IC=1
# starts from rest: the run's copy of sim2.yaml loses its initial_conditions (simulation 1's state
# lives on the original mesh; the storage at scale, scale_mesh.sbatch, needs none). SIM1 starts the
# strokes from another containment (LDP24A: a sim1.sbatch SUFFIX, e.g. $CASE/s1_s0_proj/sim1). A
# run whose folder exists is skipped: nothing is overwritten. The machine: ../../machine.sh.
set -u
SFEM_ROOT=${SFEM_ROOT:-/ritom/scratch/cscs/zulianp/sfem-prony-md}
. "$SFEM_ROOT/workflows/ldp_containment/machine.sh"
SRC=$SFEM_ROOT
PLAYGROUND=${PLAYGROUND:-${SFEM_BUILD:-$SRC/build-cuda}/playground}
T=$SRC/workflows/ldp_containment/transient
# CASE_ARGS: the element's own options (LDP24A TET10: its QPs need up to 60,000 iterations, sim2.yaml).
CASE_ARGS=""
case ${PUMP:-LDP24A}/${ELEMENT:-TET4} in
  LDP24A/TET4) CASE=$LDP_CASES/LDP24A_r100; SIM1=${SIM1:-$CASE/s1_s0/sim1}; PREFIX=${PREFIX:-la_s0}; DB=solid; FILES=LDP24A ;;
  LDP24A/TET10) CASE=$LDP_CASES/LDP24A_r100; SIM1=${SIM1:-$CASE/s1_p2/sim1}; PREFIX=${PREFIX:-la_p2}; DB=solid_p2; FILES=LDP24A
                CASE_ARGS="--set contact.node_sdf.qp.max_it=60000" ;;
  FF200/TET4) CASE=$LDP_CASES/FF200_ExodusMesh; SIM1=$CASE/prony3_sim1/sim1; PREFIX=${PREFIX:-tp9_s0}; DB=solid; FILES=FF200_ExodusMesh ;;
  FF200/TET10) CASE=$LDP_CASES/FF200_ExodusMesh; SIM1=$CASE/p2_sim1/sim1; PREFIX=${PREFIX:-tp9_p2}; DB=solid_p2; FILES=FF200_ExodusMesh ;;
  *) echo "unknown PUMP/ELEMENT ${PUMP:-LDP24A}/${ELEMENT:-TET4}"; exit 1 ;;
esac
I="--set solver.linear.format=INEXACT --set solver.linear.inexact.store"
E="--set solver.linear.inexact.encoding"

tangent_args() {  # <tangent>
  local t=${1%-np} a
  case $t in
    bsr64) a="--set solver.linear.format=BSR --set solver.linear.storage_bytes=8" ;;
    bsr32) a="--set solver.linear.format=BSR --set solver.linear.storage_bytes=4" ;;
    # The rows layout on both meshes: on the valves' TET10 (1.1M block rows) it is 10% faster and 19%
    # smaller than the SELL that `auto` takes from 2^20 block rows (bench_inexact "rows f16", GH200).
    qbsr16) a="$I=bsr $E=f16 --set solver.linear.inexact.layout=rows" ;;
    em32) a="$I=element_matrix $E=f32" ;;
    em16) a="$I=element_matrix $E=f16" ;;
    em8p) a="$I=element_matrix $E=i8pair" ;;
    pt32) a="$I=points $E=f32" ;;
    pt16) a="$I=points $E=f16" ;;
    pt8md) a="$I=points $E=i8md" ;;
    *) return 1 ;;
  esac
  [ "$t" != "$1" ] && a="$a --set solver.newton.tangent_projection=none"
  echo "$a"
}

history_args() {  # <history>[_p<P>][_sr][_plain][_s32], _sr and _plain in either order (quant_study.sbatch: grid6_sr_plain)
  local h=$1 a="" p=0 horizon=-1 stress=full rounding=nearest
  case $h in *_s32) stress=float32; h=${h%_s32} ;; esac
  while :; do
    case $h in
      *_sr) rounding=stochastic; h=${h%_sr} ;;
      *_plain) horizon=0; h=${h%_plain} ;;
      *) break ;;
    esac
  done
  case $h in *_p[0-9]*) p=${h##*_p}; h=${h%_p*} ;; esac
  local tol=""
  local budget=""
  case $h in qblock[0-9]) tol=1e-${h#qblock}; h=quant_block ;; esac
  # A budget's fallback, for the terms it does not set (PronyRelaxation::budget_step 0): q7's tolerance.
  case $h in qbudget*[!0-9p]* | qbudget*p*p*) return 1 ;; qbudget[0-9]*) budget=$(echo "${h#qbudget}" | tr p .); tol=1e-7; h=quant_block ;; esac
  case $h in full | float32 | float16 | int16_scaled | int8_scaled | float16_md | int8_md | quant_block) ;; *) return 1 ;; esac
  a="--set material.relaxation.iso.history_storage=$h --set material.relaxation.iso.stress_storage=$stress"
  [ -n "$tol" ] && a="$a --set material.relaxation.iso.history_tolerance=$tol"
  [ -n "$budget" ] && a="$a --set material.relaxation.iso.history_error_budget=$budget"
  [ $rounding = stochastic ] && a="$a --set material.relaxation.iso.history_rounding=stochastic"
  a="$a --set material.relaxation.iso.history_elements_per_mean=$p"
  [ $horizon = 0 ] && a="$a --set material.relaxation.iso.remainder_horizon=0"
  echo "$a"
}

go() {  # <run>
  local run=$1 tangent=${1%%__*} rest=${1#*__} history targs hargs W start
  local snap=()
  history=${rest%_*}
  targs=$(tangent_args "$tangent") || { echo "$run: unknown tangent $tangent"; return; }
  hargs=$(history_args "$history") || { echo "$run: unknown history $history"; return; }
  case " ${SNAP_RUNS:-} " in *" $run "*) snap=(--set "output.history_snapshots={times: [${SNAP}]}") ;; esac
  W=$CASE/${PREFIX}_$run
  [ -e "$W" ] && { echo "$run: $W exists; give a new PREFIX"; return; }
  mkdir -p "$W"; cd "$W" || return
  ln -s "$SIM1" sim1
  case ${PUMP:-LDP24A} in
    LDP24A) cp "$T/LDP24A/pv_load.csv" "$T/LDP24A/sv_load.csv" . ;;
    FF200) cp "$T/fp70_membrane_pressure.csv" . ;;
  esac
  # The case file reads db/solid (mesh and side-set files); TET10 reads db/solid_p2.
  sed "s#\.\./db/solid/#../db/$DB/#g; s#path: \.\./db/solid\$#path: ../db/$DB#" "$T/$FILES/sim2.yaml" > sim2.yaml
  # The block from initial_conditions: to the next top-level key, in this run's copy.
  [ "${NO_IC:-0}" = 1 ] && sed -i '/^initial_conditions:/,/^[a-z]/{/^initial_conditions:/d;/^[a-z]/!d}' sim2.yaml
  start=$(date +%s.%N)
  # shellcheck disable=SC2086
  SMESH_TRACE_FILE=$W/smesh.trace.csv $SFEM_LAUNCH_GPU "$PLAYGROUND" sim2.yaml \
      --set execution_space=device $CASE_ARGS $targs $hargs ${snap[@]+"${snap[@]}"} ${EXTRA:-} \
      --set output.path=sim2 --set output.history_csv=sim2/history.csv > run.log 2>&1
  local rc=$?
  echo "$ELEMENT $run rc=$rc wall=$(echo "$(date +%s.%N) - $start" | bc)s steps=$(grep -cE '^step .*converged' run.log)" \
       "failed=$(grep -c 'attempt failed' run.log) node=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-?}"
}

# Sourced (qp_window.sbatch), only the definitions.
[ "${BASH_SOURCE[0]}" != "$0" ] && return 0
for run in ${RUNS}; do
  sfem_throttle
  go "$run" &
done
wait
