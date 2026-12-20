# Local replay for TIC 52869343

The [report](../../../mceg/evidence/20261219/tic52869343/README.md) describes the analysis and limits. This is a target-specific follow-up with repository revision 45cd96f2c55f43f2cc24d579095963c4d591d149. No manuscript selection changes. Use a fresh sibling directory under results/followup, copy the Python scripts and change into that directory. Keep the project root on PYTHONPATH. Use the fitting environment for calculations plus pandas and scikit-learn, and the pixel environment for PRFs. These are the commands from the follow-up directory.

```bash
export PYTHONPATH=$(realpath ../../..) OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PATH="$PYTHONPATH/.venv-nuts/bin:$PATH"
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
export PIX=/tmp/gaiatessslb-reorg-env/bin/python
python fetch.py
python extra.py
"$PIX" cut.py prf
python search.py
python photo.py
python checks.py
python scramble.py
python phase_trials.py
python sed.py
"$PIX" pixels.py
"$PIX" sky.py
python joint.py
JAX_PLATFORMS=cuda python ensemble.py wd 4000 52869343 15 40 weighted
JAX_PLATFORMS=cuda python ensemble.py dark 4000 52869344 15 40 weighted
JAX_PLATFORMS=cuda python control_fit.py
python summary.py null 3500 1000
for model in wd dark; do
    python summary.py "$model" 4000 1000
    python validate.py "$model" 4000 1000
done
JAX_PLATFORMS=cuda python independent.py
python sensitivity.py
python display.py
python plot.py
python visibility.py
```

The first three commands access public archives. The shared epoch downloader prints the original target label in its console summary. The corrected epoch_data_summary.json and individually checked source IDs refer to 5583084926455785728. The initial TAP probe for a table named with the suffix supplementary failed. The actual supp table returned zero rows. The main AstroSpectroSB1 row is used. Products in raw include VOTable, CSV, FITS and ZIP originals.

The raw ensemble arrays are in sampled coordinates. In *_weighted_4000.npz and dark_null_3500.npz, the columns labeled lambda0 and m2 store a time offset in days at cycle 90 and K in km/s, respectively. Use *_samples.npz for physical coordinates and derived quantities. The dimensions of unflattened samples are saved time, half-ensemble, flattened group and walker. Reshape the last dimension to (4, 16) before combining the two halves for diagnostics. Only wd and dark contain an astrophysical photometric signal. The null file includes unused hypothetical dark-lens predictions. The reference origin for lambda0 is slc6.data.TREF. Natural logs in the parameter file use the native units of the model. The seed for each forecast and each control experiment is in its source file.

The exposure and filter checks are saved in *_validation.csv. The log determinant tests are in validate_*.log. Other compact outputs include windows.csv, amplitudes.csv, sensitivity.csv, centroids.csv, stack.json, phase.csv, priors.csv, sed.csv and the two-page PDF. Generated selection and posterior inputs stay outside the manuscript inventory.
