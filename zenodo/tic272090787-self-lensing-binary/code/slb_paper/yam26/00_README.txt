yam26 : the star in the online tables of Yamaguchi et al. (2026, PASP 138, 024201)

The tables (corrected files of the Corrigendum, PASP 138, 079201) list Gaia DR3 5213080743808714112 with three FEROS
velocities (the same three spectra as in the paper, reduced by those authors with the CERES pipeline), atmospheric
parameters and absolute abundances.  The tables are not redistributed here.

y01_compare.py     velocities, K1 from their velocities, parameters, [Ba/Fe] and [Y/Fe]  -> y01_compare.json, .log.txt
                   (numbers of the paragraph on their velocities in Section 4.3, of the sentence on their results in
                   Section 4.4, and of the sentence on metallicity in Section 8.2)
y02_convention.py  test of the iron abundance behind their [Ba/Fe]                        -> y02_convention.log.txt
Run: python -I <script> <folder with paspae862bsupp1.csv ... paspae862bsupp4.csv>
