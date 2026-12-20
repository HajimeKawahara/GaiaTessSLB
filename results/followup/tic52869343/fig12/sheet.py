"""Set the two standalone vector figures and their reading notes on one page."""
import json,csv,sys,os,subprocess
from pathlib import Path
folder=Path(sys.argv[1])
a=json.loads((folder/'analysis.json').read_text())
table={r['parameter']:r for r in csv.DictReader((folder/'posterior_summary.csv').open())}
p={k:float(row['median']) for k,row in table.items()}
def interval(k,n):
    median=p[k]
    low=median-float(table[k]['q16'])
    high=float(table[k]['q84'])-median
    return f'{median:.{n}f}^{{+{high:.{n}f}}}_{{-{low:.{n}f}}}'
s=a['signed_amplitudes']['secondary']['all']
tag='Pilot fit' if a['run']=='pilot' else ('Joint DA fit' if a['status']=='complete' else 'Joint fit under review')
source=r"""\documentclass[10pt]{article}
\usepackage[paperwidth=210mm,paperheight=280mm,left=12mm,right=12mm,top=11mm,bottom=10mm]{geometry}
\usepackage[T1]{fontenc}
\usepackage[scaled=0.94]{helvet}
\usepackage{graphicx,xcolor,microtype}
\renewcommand{\familydefault}{\sfdefault}
\definecolor{ink}{HTML}{0F172A}
\definecolor{blue}{HTML}{075985}
\definecolor{slate}{HTML}{43546A}
\definecolor{rule}{HTML}{AFC9D4}
\pagestyle{empty}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0pt}
\newcommand{\sectionlabel}[2]{\textcolor{blue}{\bfseries\small FIGURE #1}\hspace{2.5mm}{\bfseries\large #2}\par\vspace{1.8mm}}
\newcommand{\divider}{\par\nointerlineskip\vspace{2mm}\textcolor{rule}{\rule{\linewidth}{.45pt}}\par\vspace{2.8mm}}
\pdfinfoomitdate=1
\pdftrailerid{}
\pdfinfo{/Title (TIC 52869343 - Archival imaging and joint orbit)}
\begin{document}\color{ink}\raggedright
{\fontsize{21}{23}\selectfont\bfseries TIC 52869343}\hfill{\small\bfseries\color{blue} SELF-LENSING CANDIDATE}\par
\vspace{1.1mm}
{\small\color{slate}Gaia DR4 5583084926455785728\quad $G=13.080$\hfill TESS sectors 6, 7, 33, 34, 87, 108, 109, 110}
\divider
\sectionlabel{1}{Archival field and individual pulse positions}
\includegraphics[width=\linewidth]{../pixels/tic52869343_centroid_offsets.pdf}\par
\vspace{1.5mm}
{\small The 2MASS $J$ image spans 310 arcsec with east to the right. The dashed squares delimit the central 70 arcsec. Outlined triangles show the 12 pulse centroids relative to the pulse-masked sector means. Faint triangles show 67 artificial pulses per event. The purple cross is the mean of the observed offsets. The S110 position reached the fitting boundary. All 12 offsets lie within the 95\% radii measured from the injection medians. Blending remains possible.\par}
\divider
\sectionlabel{2}{TESS photometry, Gaia astrometry and radial velocities}
\includegraphics[width=\linewidth]{tic52869343_joint_fit_orbit_inset.pdf}\par
\vspace{1.5mm}
{\small Gray points retain the correlated noise after removal of local quadratic baselines. Black points are 20-minute bins. The blue curves show medians at fixed times, with 68\% and 95\% bands. Residuals use the actual exposures. The S7 primary lacks enough baseline for this fit. The inset shows the median photocentre orbit with east to the left. Short black segments are perpendicular to each scan. Across-scan positions come from the model.\par}
\vspace{4.2mm}\divider
{\color{blue}\bfseries @TAG@}\hspace{3mm}$P=@P@$ d\hfill $M_2=@M@\,M_\odot$\hfill Primary peak $@H@$ ppm\par
\vspace{1.5mm}
{\small The intervals span the 16th to 84th percentiles under a hydrogen-atmosphere white dwarf model with an upper mass limit of $1.30\,M_\odot$. The typical predicted eclipse is $@SEC@$ ppm deep when measured at each draw's own conjunction. Timing uncertainty can wash it out at fixed phase. A signed fit at one representative geometry gives $@D@\pm@E@$ ppm in dimming. The data leave the companion type open.\par}
\vfill\divider
{\footnotesize\color{slate}Adapted from Kawahara et al. (2026), Figs. 1 and 2\hfill 2MASS All-Sky Atlas $\cdot$ TESS $\cdot$ Gaia DR4}
\end{document}
"""
for name,val in dict(TAG=tag,P=interval('period',6),M=interval('m2',3),H=interval('peak_ppm',0),SEC=f"{p['secondary_depth_10min_ppm']:.0f}",
                     D=f"{s['amplitude_ppm']:.0f}",E=f"{s['error_ppm']:.0f}").items():
    source=source.replace('@'+name+'@',val)
assert '@' not in source
stem='tic52869343_figures'
(folder/(stem+'.tex')).write_text(source)
env=dict(os.environ,SOURCE_DATE_EPOCH='1797724800',TZ='UTC')
subprocess.run(['pdflatex','-no-shell-escape','-halt-on-error','-interaction=nonstopmode',stem+'.tex'],cwd=folder,env=env,check=True)
pdf=subprocess.check_output(['pdfinfo',stem+'.pdf'],cwd=folder,text=True)
assert int(next(k for k in pdf.splitlines() if k.startswith('Pages:')).split()[1])==1
