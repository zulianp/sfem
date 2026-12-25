#!/usr/bin/env bash
# The operator's application, packed and standard, on about N^3 HEX8 cells of each kind of mesh, by
# 100 iterations of CG (they stop there, not at the tolerance). N defaults to 160.

set -e

if [[ -z "$SFEM_PATH" ]]
then
	echo "SFEM_PATH=</path/to/sfem/installation> must be defined"
	exit 1
fi

export PATH=$SFEM_PATH/bin:$PATH

N=${N:-160}

run() {
	echo -n "$1: "
	shift
	args=()
	for o in "$@"
	do
		args+=(--set "$o")
	done
	$LAUNCH poisson poisson.yaml --set output.path= --set solver.linear.rtol=0 --set solver.linear.max_it=100 "${args[@]}" | grep dofs || true
}

for packed in true false
do
	run "HEX8 packed=$packed"  "mesh.packed=$packed" "mesh.box.n=[$N,$N,$N]"
	run "TET4 packed=$packed"  "mesh.packed=$packed" "mesh.box.n=[$N,$N,$N]" mesh.box.type=TET4
	run "TET10 packed=$packed" "mesh.packed=$packed" "mesh.box.n=[$((N / 2)),$((N / 2)),$((N / 2))]" mesh.box.type=TET4 mesh.promote_to_p2=true
done

run "HEX8 in macro elements of 8^3" "mesh.box.n=[$((N / 8)),$((N / 8)),$((N / 8))]" mesh.semistructured_level=8
