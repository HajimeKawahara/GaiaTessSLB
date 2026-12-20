#!/usr/bin/env bash
set -eu
here=scripts/tic63082902
key=$(sha256sum "$here"/{inputs,orbit,model,sample,summarize,verify,predict}.py | sha256sum | cut -c1-16)
export TMPDIR="/tmp/tic63082902-$key"
mkdir -p "$TMPDIR"
bash "$here/run.sh" "$@"
