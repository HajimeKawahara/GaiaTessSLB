#!/usr/bin/env bash
set -eu
here=scripts/tic63082902
folder=results/followup/tic63082902/$1
bash "$here/analysis.sh" absolute "$@"
bash "$here/analysis.sh" absolute_review "$folder"
