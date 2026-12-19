Moving sources
==============

A moving object crossing a TESS aperture can mimic a short brightening.
In `TIC 17592832 <objects/17592832.html>`__ the bright spot moves up
the image in Sector 44 and to the right in Sector 72. The cross marks
the fixed position of the target. Read each sequence from left to right, then top to bottom.

.. raw:: html
   :file: _generated/motion.html

How we checked the images
-------------------------

We screened all four lists of single brightenings with search score ≥ 6.
We used the final replacement photometry where available and imposed
no condition on Gaia conjunction time, predicted lensing amplitude or
repetition. We rechecked existing images regardless of light-curve shape.

For additional cutouts we required the initial light-curve shape test,
a TIC match, a width up to 12 hours, an aperture signal-to-noise ratio
of at least 6, an absolute background ratio at most 3 and a photocentre
drift statistic of at least 4. The drift statistic measures the
antisymmetric component of centroid motion relative to the scatter
in the two coordinates. These cuts prioritize images for review.

We divided each 9 × 9 pixel difference sequence into nine time slices
within 1.05 search widths on either side of the trigger. We fitted
a straight line to the brightest pixels. For visual review we required
at least five aligned peaks, a span of at least 3.5 pixels, a fitted
position within 3 pixels of the target at the trigger time, an RMS
scatter at most 0.7 pixel and a track score of at least 8. The score
rewards longer, higher contrast tracks and penalizes scatter and offset.

For a supplemental image check we allowed the predicted stray-light
bit (2048) when no quality-zero measurement was available. Such tracks
require at least seven aligned peaks with mean contrast ≥ 5 in units
of the robust spatial scatter. We flag these cases in the event CSV.
The separate PRF fit still uses only quality-zero images. For TIC 49456151
in Sector 63 we shifted the image centre two pixels away from the detector
edge and measured the light at the target's original sky position.

We retained a compact moving excess with a usable native-cadence
measurement. A centroid shift alone can also arise from image motion
or background changes. The event pages show the evidence for each
retained detection. Pixel coordinates start at (0, 0) in the lower left.
We do not identify specific asteroids or infer completeness.
