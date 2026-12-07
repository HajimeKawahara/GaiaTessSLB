External input archive used for the TIC 272090787 comparison

Author: Gary Aryg
Title: Reproduction archive: A Self-lensing White Dwarf 123 pc Away:
       TESS Pulses and Occultations in the Gaia Astrometric Binary TIC 272090787
DOI: https://doi.org/10.5281/zenodo.24505735
Local archive directory: tic272090787-self-lensing-binary/
Version in its README: 1.0, prepared 2026-11-24

The supplied archive is kept intact as an external scientific input. Its
MANIFEST.txt records 560 files and 201,627,635 bytes, excluding MANIFEST.txt
itself and SHA256SUMS. The weighted joint posterior is needed to reconstruct
the WD temperature/radius comparison, so the data products are retained.

The archive's own README.txt, LICENSE.txt, MANIFEST.txt and SHA256SUMS are the
authoritative source records. Scripts are MIT-licensed; the author's data
products/documents are CC BY 4.0. Third-party material retains the provider's
terms, as listed in the original README section 9. No repository-wide licence
is substituted for these notices.

From the repository root, run:
    bash run_results.sh comparison

Our comparison verifies every manifest-listed file and the saved posterior
quantiles, reads the archive products, and writes results under
results/full_sample/candidate_272090787/joint_model/zenodo_comparison/.
It does not run the archive's analysis scripts or repeat its fit.
