"""Record explicit visual decisions on fixed compact-pilot diagnostic plots."""
from scripts.search.search_compact import OUT
from scripts.search.expand_compact import read
from scripts.common.pulse_search import write_csv


def record(groups):
    reviewed={r['tic_id']:r for r in read(OUT/'periodic_review.csv')}
    path=OUT/'periodic_vetting.csv'
    ledger={r['source_id']:r for r in read(path)}
    for category,reason,tics in groups:
        for tic in tics:
            row=reviewed[str(tic)]
            ledger[row['source_id']]={**row,'vetting':'pending' if category=='pending' else 'retained' if category=='candidate' else 'rejected',
                'vetting_category':category,'reason':reason,'manual_lightcurve_review':True,
                'vetting_scope':'Detected positive signal associated with this Gaia orbit; not a classification of all system components.'}
    write_csv(path,list(ledger.values()))
    print('Recorded periodic reviews:',len(ledger))
