Data behind Figure 1 of
"A Self-lensing White Dwarf 123 pc Away: TESS Pulses and Occultations in the
Gaia Astrometric Binary TIC 272090787" (G. Aryg)

The archive holds the detrended TESS photometry of the 11 self-lensing pulses
and 7 occultations of TIC 272090787 that is plotted in Figure 1 (folded light
curves, left; the seven occultation epochs, right, top; the mid-times of the
O-C diagram, right, bottom) and in Figure 2 (the 11 pulses one by one).

Files
-----
dbf_photometry.txt   AAS machine-readable table (fixed-width ASCII with a
                     byte-by-byte description; readable with
                     astropy.io.ascii.read(..., format="mrt")).  11,823 rows,
                     one per cadence of the 18 events.  Columns: event type,
                     orbit number n, TESS sector, cadence (s), photometric
                     product, share of the target in the aperture flux,
                     BJD_TDB (d), time from the adopted ephemeris (hr), time
                     from mid-event as plotted (hr), detrended relative flux
                     minus one (ppm), its uncertainty (ppm), the best-fit
                     light-curve model (ppm), and an epoch flag.
dbf_epochs.csv       Comma-separated values with a commented header.  18 rows,
                     one per event: the entries of Table 1 of the paper
                     (mid-time in BJD_TDB - 2457000, amplitude in ppm, with
                     errors), the O-C values plotted in Figure 1 (minutes),
                     a flag (Flag), the photometric product (Product), and the
                     cadence, number of points, baseline order, residual rms
                     (ppm), red-noise factor, and dilution share of each epoch.

Flags
-----
0 = epoch used in the fit; 1 = used in the fit but compromised (sector 27:
scattered light under the pulse; sector 88: the unflagged data end 6.3 hr
after mid-pulse); 2 = the sector-87 occultation, shown but not used in the
fit.

Relation to the figures
-----------------------
Figure 1, left:   points with Flag 0 or 1, binned in the column dtFig as
                  weighted means (weights 1/e_Flux^2) in bins centered on
                  zero, 20 minutes wide for the pulses and 30 minutes for the
                  occultations; the error bar is (sum of weights)^(-1/2).
Figure 1, right, top:  the occultation rows epoch by epoch, plain means in
                  30 minute bins of dtFig with edges at multiples of 0.5 hr,
                  error bar e_Flux/sqrt(N).
Figure 1, right, bottom:  column OmC of dbf_epochs.csv: mid-times minus a
                  straight line fitted to the 11 pulse mid-times
                  (occultations: relative to phase 0.5 of that line).
Figure 2:         the pulse rows epoch by epoch; gray = 10 minute means where
                  the cadence is shorter, blue = 30 minute means with error
                  e_Flux/sqrt(N); last panel = weighted means of all 11
                  epochs in 20 minute bins.

Conventions
-----------
Times are BJD_TDB at mid-cadence.  Fluxes are in parts per million of the
flux of the target alone: the aperture flux was normalized to the sector
median, corrected for the light of neighboring stars with the tabulated share,
and the polynomial baseline of the epoch, fitted together with the model, was
subtracted.  Positive values are brighter.  The uncertainty is one value per
epoch and includes the red-noise factor.  The model column is the best-fit
(maximum a posteriori) light-curve model drawn in the figures, which has an
impact parameter b = 0.65: pulse height 1067.5 ppm, occultation depth
526.9 ppm.  The values adopted in the paper are posterior medians (1064 and
513 ppm).  For the pulses the amplitude in dbf_epochs.csv is the parameter K
of Equation (1) of the paper; the peak of the plotted model is 1.067 K, and in
the adopted solution (b = 0.60) the peak is 1.09 K.  Full details are in the
notes of each file.
