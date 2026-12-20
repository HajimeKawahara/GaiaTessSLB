#!/usr/bin/env bash
# Named refit with the same physics, observation model and sampler.
set -eu
tag=$1
shift
here=scripts/tic63082902
folder=results/followup/tic63082902/$tag
key=$(sha256sum "$here"/{inputs,orbit,model,sample,summarize,verify}.py | sha256sum | cut -c1-16)
export TMPDIR="/tmp/tic63082902-$key"
mkdir -p "$TMPDIR"
bash "$here/run.sh" sample geometry --folder "$folder" "$@"
bash "$here/run.sh" summarize "$folder"
bash "$here/run.sh" verify "$folder" "$folder/validation.json"
