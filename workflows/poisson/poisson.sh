#!/usr/bin/env bash
# Runs a case of this folder (poisson.yaml by default) and writes its result for ParaView:
#
#   ./poisson.sh [case.yaml] [--set key.path=value]...

set -e

if [[ -z "$SFEM_PATH" ]]
then
	echo "SFEM_PATH=</path/to/sfem/installation> must be defined"
	exit 1
fi

export PATH=$SFEM_PATH/bin:$PATH

case=poisson.yaml
if [[ "$1" == *.yaml ]]
then
	case=$1
	shift
fi

$LAUNCH poisson "$case" "$@"

output=$(dirname "$case")/output_$(basename "$case" .yaml)
if [[ -d "$output" ]]
then
	raw_to_db "$output/mesh" "$output/u.xdmf" -p "$output/out/u.*"
fi
