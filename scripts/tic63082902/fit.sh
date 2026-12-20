#!/usr/bin/env bash
set -eu
name=$1
shift
here=scripts/tic63082902
work=results/followup/tic63082902
# Keep Numba's cached calls aligned with imported, compiled dependencies.
key=$(sha256sum "$here"/{inputs,orbit,model,sample,summarize,verify}.py | sha256sum | cut -c1-16)
export TMPDIR="/tmp/tic63082902-$key"
mkdir -p "$TMPDIR"
bash "$here/run.sh" sample "$name" "$@"
bash "$here/run.sh" summarize "$work/$name"
bash "$here/run.sh" verify "$work/$name" "$work/$name/validation.json"
