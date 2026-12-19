Sector 105 · One brightening across four cameras
==================================================

**41 targets brightened near BTJD 4231.42.** Their search centers span about
60 minutes, although the brightenings themselves last several hours.
Each target passed the individual light-curve screen. The shared timing and
shape become clear when the stars are plotted together.

.. raw:: html

   <a class="figure" href="_static/plots/sector105.png"><img src="_static/plots/sector105.png" alt="Light curves of 24, 8, 4 and 5 stars in cameras 1 through 4, aligned to the same absolute time"></a>
   <p class="caption">Each blue trace shows one target in 30-minute bins. Dark points show the median per camera. The shaded interval covers the central three hours. We subtracted a line fitted 4–12 hours from the common reference time. No star was shifted to align its peak.</p>

A test on additional stars
--------------------------

All 41 targets used our TESScut aperture photometry. Thirty came from
Selection 1, one from Selection 3 and ten from Selection 4. A separate
event on `TIC 220019008 <objects/220019008.html>`__ near BTJD 4223.55
falls outside the shared interval. To check whether selection or the
custom extraction could explain the coincidence, we used **all 392
Selection 1 and 2 target light curves in Sector 105**. After setting
aside the 30 shared targets, there were 340 other TESScut and 22 SPOC
light curves. The comparison sample includes objects that never passed
the pulse screen.

For each light curve we subtracted a straight line fitted 3–6 hours on
either side of BTJD 4231.42. The mean residual within ±1.5 hours gives
the contrast. We repeated the measurement 12 and 24 hours earlier.
A positive sign means the center was brighter than the local baseline.
The 41 selected stars are shown separately to make the selection bias clear.

* **TESScut** uses the sky-subtracted aperture before and after removal
  of three principal components derived from outer pixels.
* **SPOC** uses the supplied SAP and PDCSAP columns. These are two
  reductions of the same observations.

.. raw:: html
   :file: _generated/case.html
