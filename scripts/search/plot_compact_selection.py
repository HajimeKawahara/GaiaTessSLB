"""Plot the exploratory mass-period space and the fixed TESS pilot."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scripts.search.expand_compact import OUT, read
from scripts.search.search_compact import OUT as PILOT

parent=read(OUT/'ranked_ms_sources.csv');selected=read(PILOT/'targets.csv')
fig,ax=plt.subplots(figsize=(9,6),layout='constrained')
ax.scatter([float(r['period_days']) for r in parent],[float(r['conditional_sampled_companion_mass_msun']) for r in parent],
           s=4,alpha=.12,color='0.45',rasterized=True,label='Ranked gravity-filtered parent')
colors={'WD hypothesis':'C0','NS-mass hypothesis':'C1','BH-mass hypothesis':'C3'}
for label,color in colors.items():
 group=[r for r in selected if r['lens_hypothesis']==label]
 ax.scatter([float(r['period_days']) for r in group],[float(r['conditional_sampled_companion_mass_msun']) for r in group],
            color=color,s=25,edgecolor='white',linewidth=.3,label=f'{label}: pilot {len(group)}')
ax.add_patch(Rectangle((50,.3),950,1.1,fill=False,linestyle='--',edgecolor='C0',lw=1.4,label='Earlier WD period / sampled-mass box'))
ax.set(xscale='log',yscale='log',xlim=(.45,3300),ylim=(.25,110),xlabel='Gaia orbital period (days)',
       ylabel=r'Companion mass under dark-companion hypothesis ($M_\odot$)',title='Gaia–TESS expanded search: hypotheses, not compact-object identifications')
ax.legend(fontsize=9,loc='upper left');ax.grid(alpha=.15,which='both')
fig.savefig(OUT/'mass_period_selection.png',dpi=180)
fig.savefig(OUT/'mass_period_selection.pdf')
plt.close(fig)
print(OUT/'mass_period_selection.png')
