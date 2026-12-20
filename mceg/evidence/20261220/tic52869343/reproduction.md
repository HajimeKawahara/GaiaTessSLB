# Reproducing the TIC 52869343 analysis

[SLB candidate (SLC) review](README.md) · [English analysis note](tic52869343_en.pdf) · [Archived report](tic52869343_report.pdf) · [Earlier follow-up](../../20261219/tic52869343/README.md)

## Rebuild the English note and archived report

Run from the repository root with Bash and pdfLaTeX. The [English note](tic52869343_en.tex) updates the SkyDex citation on page 3 of the [archived report](tic52869343_report.tex). Both use the figures in `pixels/`, `joint/` and `phase/` and require no trial store.

```bash
p=mceg/evidence/20261220/tic52869343
typeset=$(mktemp -d)
(
    set -e
    cd "$p"
    export SOURCE_DATE_EPOCH=1797724800 TZ=UTC
    tex=(pdflatex -no-shell-escape -halt-on-error -interaction=nonstopmode -output-directory="$typeset")
    for pass in 1 2
    do
        "${tex[@]}" tic52869343_en.tex
        "${tex[@]}" tic52869343_report.tex
    done
)
printf '%s\n' "$typeset"/*.pdf
```

The [rendering environment](../../../../results/followup/tic52869343/fig12/rendering_environment.json) identifies the original TeX and Poppler versions.

## Verify the evidence

Use Python 3.12 and the [pinned reader](../../../requirements.txt). The [earlier follow-up checks](../../../README.md#tic-52869343) cover three trials. The [figure and report checks](README.md#mceg-record) cover the four figure trials and the report. The decision and exploration checks run from the checkout. Expect `PENDING` while the companion identity and source attribution remain open. The eight product audits also require the local object store.

## Replay the analyses

The [initial search and fits](../../../../results/followup/tic52869343/README.md) and the later trial scripts retain their recorded paths under `results/followup/tic52869343/`. Raw data and full chains remain local. The [multiwavelength trials](../../20261219/tic52869343/multiwavelength.md#evidence-and-replay) and [figure trials](README.md#mceg-record) list the exact inputs, commands and outputs.

For each trial, restore the `inputs` in its `start.json` under a fresh root. For a digest `H`, copy `results/trial-store/objects/sha256/<first two characters of H>/<H>` to the recorded relative path and verify its SHA-256. Supply `.venv-nuts` at the new root using the [analysis environment](../../../../results/followup/tic52869343/aux/analysis-environment.json). Set `PIX` and `XP` to the [pixel](../../../../results/followup/tic52869343/aux/pixel-environment.json) and [GaiaXPy](../../../../results/followup/tic52869343/aux/gaiaxpy-requirements.txt) interpreters where needed. The mass and NUTS commands use CUDA.

Run the recorded command from the fresh root and compare outputs with `finish.json`. The [earlier replay](../../20261219/tic52869343/replay.json) documents numerical differences in the CUDA mass calculation. The [image](pixels/replay.json), [joint](joint/replay.json) and [phase](phase/replay.json) display checks use saved inputs and require no new sampling.
