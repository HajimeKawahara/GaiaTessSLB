"""Append the full-orbit phase check to the one-page joint fit summary."""
import json,os,subprocess,sys
from pathlib import Path
joint,out=map(Path,sys.argv[1:])
head=(joint/'tic52869343_figures.tex').read_text().split(r'\begin{document}')[0]
head=head.replace('Archival imaging and joint orbit','Figures 1 to 3')
model=json.loads((out/'prediction.json').read_text())
data=json.loads((out/'tic52869343_phasecurve_full_phase_data.json').read_text())
tests=json.loads((out/'qlp_tests.json').read_text())
fold=json.loads((out/'fold_checks.json').read_text())['fit_to_fold']
control=json.loads((out/'aperture_tests.json').read_text())
def amplitude(d):
    return f"{d['amplitude_ppm'][0]:+.0f}"+r'\pm'+f"{d['sector_bootstrap_sd_ppm'][0]:.0f}"
text=head+r"""\usepackage{pdfpages}
\begin{document}
\includepdf[pages=1]{@FIRST@}
\color{ink}\raggedright
{\fontsize{21}{23}\selectfont\bfseries TIC 52869343}\hfill{\small\bfseries\color{blue} ORBITAL PHOTOMETRY}\par
\vspace{1.1mm}
{\small\color{slate}TESS QLP simple aperture photometry\hfill Sectors 6, 7, 33, 34 and 87}
\divider
\sectionlabel{3}{Full orbital phase curve and fixed Doppler-beaming prediction}
\begin{minipage}[c]{.66\linewidth}
\includegraphics[width=\linewidth]{tic52869343_phasecurve_prediction.pdf}
\end{minipage}\hfill
\begin{minipage}[c]{.305\linewidth}
\small\raggedright
\textbf{Predicted semi-amplitudes}\par
\vspace{1mm}Beaming $@B@$ ppm\\
Ellipsoidal $@E@$ ppm\par
\vspace{3.5mm}
\textbf{QLP beaming estimate}\par
\vspace{1mm}220 bins $@F@$ ppm\\
All epochs $@A@$ ppm\\
Masked $@M@$ ppm\par
\vspace{3.5mm}
The sign agrees with the Gaia RV prediction. Three sectors give a positive amplitude and two give a negative one. Under a zero signal, flipping each sector score gives an upper-tail fraction of $@H@/32$ for the masked test.\par
\vspace{3.5mm}
\textcolor{blue}{\bfseries SAP alone gives no secure beaming detection.}
\end{minipage}\par
\vspace{2mm}
{\small The 220 bins contain @N@ points and include both conjunctions. Each sector has its own linear baseline. The points average sectors equally, with standard errors from the sector residuals. The orange curve sums the intrinsic beaming and ellipsoidal predictions. Its band spans the 16th to 84th percentiles of 256 draws. Residuals use the predictions at the actual observing times. The overlay is fixed. Errors for the bin fit use sector deletion. Errors for the time-series fits use sector resampling.\par}
\divider
{\bfseries\large Sensitivity to aperture and background}\par
\vspace{1mm}
\includegraphics[width=\linewidth]{tic52869343_phasecurve_checks.pdf}\par
{\small The masked fit excludes one day on either side of each conjunction. The paired reductions use the same exposures. Adding three later sectors gives $@C@$ ppm with a 1.6-pixel aperture. The shared observations and the spread between apertures limit the interpretation.\par}
\vfill
\divider
{\footnotesize\color{slate}Adapted from Kawahara et al. (2026), Fig. 3\hfill QLP SAP $\cdot$ TESScut $\cdot$ Gaia DR4}
\end{document}
"""
vals=dict(F=f"{fold['coefficients_ppm'][0]:+.0f}"+r'\pm'+f"{fold['sector_jackknife_sd_ppm'][0]:.0f}",N=f"{data['photometry']['binned_points']:,}",FIRST=os.path.relpath(joint/'tic52869343_figures.pdf',out),B=f"{model['beam_intrinsic_ppm']['median']:.0f}",
    E=f"{model['ellip_intrinsic_ppm']['median']:.0f}",A=amplitude(tests['all_phases']),M=amplitude(tests['without_conjunctions']),
    H=tests['without_conjunctions']['null_sign_test']['positive'],C=amplitude(control['without_conjunctions']))
assert sum(r['beam_ppm']>0 for r in tests['without_conjunctions']['rows'])==3
assert data['display']['phase_bins']==220 and data['photometry']['sectors']==5
for k,v in vals.items():text=text.replace('@'+k+'@',str(v))
assert '@' not in text
stem='tic52869343_figures_1-3'
(out/(stem+'.tex')).write_text(text)
env=dict(os.environ,SOURCE_DATE_EPOCH='1797724800',TZ='UTC')
subprocess.run(['pdflatex','-no-shell-escape','-halt-on-error','-interaction=nonstopmode',stem+'.tex'],cwd=out,env=env,check=True)
pdf=subprocess.check_output(['pdfinfo',stem+'.pdf'],cwd=out,text=True)
assert int(next(l for l in pdf.splitlines() if l.startswith('Pages:')).split()[1])==2
