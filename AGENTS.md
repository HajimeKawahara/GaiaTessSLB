# Keeping the joint models current

For work on the SLB5 and SLB6 fits or their manuscript products, start with
[mceg/README.md](mceg/README.md) and [the tracking record](mceg/tracking.yaml).
Use the current entries to answer questions about the adopted fits. A historical
run may use a different observation model.

## When changing a model or adopting results

1. Check whether the change affects the physics, observation operator,
   likelihood, priors or sampling transform, including data cuts, branch
   weights and Jacobians. Review shared files for both systems. Check
   source and contract roots in [the inventory](mceg/models.yaml) when
   adding a package, variant, fit entry point or figure selection.
2. At a research milestone, record the model state in `mceg/tracking.yaml`.
   For unfinished work use `incomplete`, `stale` or `deferred` with a
   concrete `reason` and `next_review`. Retain the last adopted result
   and its evidence. A replacement should identify its predecessor via
   the old entry's `superseded_by` field. Review each changed source
   before updating a file digest.
3. When selecting a new fit, check the [model guide](mceg/adoptions/README.md).
   Update affected definitions, bindings, model revisions and independent
   expectations under `scripts/model_records/`. Generate review candidates
   separately. Check the actual posterior and manuscript inputs before
   promoting them. Account for each relation in one section and document
   numerical boundaries. Keep a distinct record for an archived fit.
4. Run the exploration check after implementation changes. Before claiming
   manuscript readiness, changing the adopted fit or preparing a PR to
   `main`, run both publication commands below. Report unresolved gaps
   explicitly. Preserve the scientific assessments unless new evidence
   supports a separate review.

## Commands from the repository root

Install the isolated reader with Python 3.12 and `mceg/requirements.txt` as
described in the model guide. Use the existing equivalent environment if
available.

```bash
.venv-mceg/bin/mceg coverage . --stage exploration
.venv-mceg/bin/mceg coverage . --stage publication
.venv-mceg/bin/python -m scripts.model_records.tests -v
```

Review a failed check before changing any pin, scope, connection or state.
A pending review allows exploration to continue. Publication needs a
complete current selection for both WD fits. These commands read the
saved products without running a new fit.
