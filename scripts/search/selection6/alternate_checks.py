"""Use the original repeat checks at the fixed best positive coherent term.

There is one alternative clock per selected source. Refresh neither its
period nor its width from the image data. Use the grid amplitudes only for
the survey column. Measure the images and compare the Gaia epochs at the
continuous times of the sampled orbit. Include the single visit trimmed
by the original coherent scoring function.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from unittest.mock import patch

from scripts.search.selection3_review import clean
from . import ROOT,load,dump,sha
from .alternate_inputs import activate,signals,locate

PREFIX='alternative_'


def clock(q,star,entries):
    e={k:q[k] for k in ('source_id','tic_id','sample','no_astro_two_body','no_nss_solution',
          'flag_bits','control_tic','up_score','up_shift_ge','up_predicted_ppm','up_draw','up_cycles',
          'inspect','dip_warning','within_scale','short_repeat','raw_repeat','both_sides')}
    key=q['source_id']+'_coherent'
    c,p,w=map(float,(q['up_center'],q['up_period'],q['up_width']))
    e.update(event_id=key,period_days=p,center_btjd=c,fit_duration_days=w,preferred_width='coherent',
             kind='coherent',new_source=star['new_source'],
             priority='reference' if q['control_tic'] else 'inspect' if q['inspect']=='True' else 'lower',
             warnings='dip' if q['dip_warning']=='True' else '',fit_cycles=len(entries),
             fit_snr=float(q['up_ppm'])/float(q['up_error']))
    visits=[]
    for v in entries:
        tc=float(v['tc'])
        visits.append(dict(event_id=key,source_id=q['source_id'],tic_id=q['tic_id'],width='coherent',
            sector=int(v['sector']),cycle=round((tc-c)/p),center_btjd=tc,duration_days=w,
            grid_btjd=float(v['grid']),original_cycle=int(v['cycle']),
            amplitude_ppm=float(v['ppm']),error_ppm=float(v['error_ppm']),local_snr=float(v['snr']),
            trimmed=v['removed']=='True'))
    assert sum(r['trimmed'] for r in visits)==1
    assert len({v['cycle'] for v in visits})==int(q['up_cycles'])
    return e,visits


def prepared(q,entries):
    sid=q['source_id']
    return (locate(sid,'field.json') is not None and
            all(locate(sid,f"s{int(v['sector']):04d}.json") for v in entries))


def dump_record(path,rec):
    blob=json.dumps(clean(rec),allow_nan=False,separators=(',',':')).encode()
    path.write_bytes(gzip.compress(blob,compresslevel=5,mtime=0))


def output(tag,smoke):
    from . import OUT
    return OUT/('smoke' if smoke else '')/(PREFIX+tag)


def scatter(e,visits,pins,base):
    """Noise scale for the dip grid, measured on the unwhitened flux."""
    from .epoch_checks import pin
    from scripts.common.pulse_search import fit_pulse,robust_sigma
    import numpy as np
    for s in sorted({v['sector'] for v in visits}):
        path=base/'sectors'/f"{e['source_id']}_s{s:04d}.json"
        pin(pins,path)
        m=load(path)['sector']
        path=base/'processed'/(m['label']+'.npz')
        pin(pins,path)
        assert m['source_id']==e['source_id'] and m['sector']==s
        with np.load(path) as data:
            t,y=data['time'],data['flux']
        for v in visits:
            if v['sector']!=s:
                continue
            f=fit_pulse(t,y,v['center_btjd'],v['duration_days'],coverage=False,bin_days=m['search_bin_days'])
            if f is None:
                level=max(robust_sigma(np.diff(y))/np.sqrt(2.),robust_sigma(y))
                v.update(noise_ppm=level*1.e6,noise_source='sector')
            else:
                v.update(noise_ppm=f['noise_ppm'],noise_source='local')
            assert np.isfinite(v['noise_ppm']) and v['noise_ppm']>0


def images(task):
    from . import repeat_images
    from .roster import BATCHES
    e,visits,smoke=task
    folder=output('images',smoke)
    extra={}
    scatter(e,visits,extra,BATCHES[e['sample']])
    with patch.multiple(repeat_images,find=locate,OUT=BATCHES[e['sample']]):
        result=repeat_images.check((e,visits))
    result['inputs'].update(extra)
    path=folder/'repeat_images/fits'/(e['event_id']+'.json.gz')
    dump_record(path,result)
    stats=dict(e,**{k:v for k,v in result['summary'].items() if k not in e})
    return stats,result['visits'],result['inputs'],{str(path.relative_to(folder)):sha(path)}


def filters(task):
    from . import continuum,dip_masks
    e,visits,smoke,preview=task
    archive=output('images',preview)
    with patch.multiple(dip_masks,find=locate,OUT=archive),patch.object(continuum,'OUT',archive):
        mask=dip_masks.case(e)
        base,listing,inputs=continuum.check(e)
    for k,h in mask['pins'].items():
        assert inputs.setdefault(k,h)==h
    assert len(visits)==len(mask['visits'])==len(listing)
    entries={v['cycle']:v for v in listing}
    combined=[]
    def merge(before,addon):
        assert before['event_id']==addon['event_id'] and before['source_id']==addon['source_id']
        return dict(before,**{k:h for k,h in addon.items() if k.startswith(('prf_','sap_'))})
    for r in mask['visits']:
        comparison=entries[r['cycle']]
        assert r['sector']==comparison['sector'] and r['center_btjd']==comparison['center_btjd']
        combined.append(merge(r,comparison))
    return merge(mask['summary'],base),combined,inputs,{}


def lookup(sid,kind,preview):
    from . import epoch_inputs as ep,OUT
    prior=ep.locate(sid,kind)
    if prior:
        return prior
    alt=OUT/'alternative'
    base=alt/'smoke/epoch_split' if preview else alt/'split'
    with patch.object(ep,'DEST',base.parent),patch.object(ep,'CACHE',base):
        return ep.locate(sid,kind)


def orbits(task):
    from . import repeat_orbits
    e,events,smoke,preview,measurements,star=task
    row=measurements.copy()
    sid=e['source_id']
    for k,v in row.items():
        if v=='':
            row[k]=None
    found={k:lookup(sid,k,preview) for k in repeat_orbits.PRODUCTS}
    for k,(_,_,flag) in repeat_orbits.PRODUCTS.items():
        assert found[k] or star[flag].lower()=='false',(sid,k)
    if not all(found.values()):
        row.update(orbit_status='missing flag')
        return row,[],{},{}
    with patch.object(repeat_orbits,'locate',lambda s,k:found[k] if s==sid else None):
        result=repeat_orbits.examine((e,row,events))
    dest=output('orbits',smoke)
    file=dest/'fits'/(e['event_id']+'.json.gz')
    dump_record(file,result['orbits'])
    summary=dict(result['row'],orbit_status='measured',sample=e['sample'])
    return summary,result['probes'],result['inputs'],{str(file.relative_to(dest)):sha(file)}


def run(sample,stage,smoke,workers,preview,ready):
    assert smoke or not (ready or preview)
    activate(sample)
    from . import CAT,OUT,FITS,epoch_checks
    from .roster import index
    from .catalog import write
    dest=output(stage,smoke)
    root=dest if smoke else CAT
    dest.mkdir(exist_ok=True,parents=True)
    pins,files={},{}
    if stage=='images':
        (dest/'repeat_images/fits').mkdir(exist_ok=True,parents=True)
    if stage=='orbits':
        (dest/'fits').mkdir(exist_ok=True)
        for f in (FITS,epoch_checks.ASTEROID):
            epoch_checks.pin(pins,f)
    if stage!='images':
        path=(output('images',preview) if preview else CAT)/'alternative_images.csv'
        epoch_checks.pin(pins,path)
        measurements=index(path,'event_id')
    tasks=[]
    for q,star,entries in signals(pins):
        if ready and not prepared(q,entries):
            continue
        e,visits=clock(q,star,entries)
        task=(e,visits,smoke)
        if stage!='images':
            if ready and e['event_id'] not in measurements:
                continue
            task+=(preview,)
            if stage=='orbits':
                if ready and not all(lookup(e['source_id'],kind,preview)
                                     for kind in ('epoch_astrometry','epoch_rv')):
                    continue
                task+=(measurements[e['event_id']],star)
        tasks.append(task)
    if stage!='images' and not ready:
        assert measurements.keys()=={t[0]['event_id'] for t in tasks}
    stats,used=[],[]
    fn={'images':images,'filters':filters,'orbits':orbits}[stage]
    with ProcessPoolExecutor(workers) as pool:
        for i,(r,rows,inputs,products) in enumerate(pool.map(fn,tasks),1):
            for k,h in inputs.items():
                assert pins.setdefault(k,h)==h
            for k,h in products.items():
                assert k not in files
                files[k]=h
            stats.append(r)
            used.extend(rows)
            if i<10 or i%10==0 or r.get('priority')=='reference':
                print(i,r['tic_id'],len(rows),*(round(float(r[k]),3) if r.get(k) not in ('',None) else '-'
                    for k in ('pc4_snr','pc4_other_snr','prf_lower_snr','fixed_delta')),flush=True)
    name=PREFIX+stage
    for file,records in [(name+'.csv',stats),(name+'_visits.csv.gz',used)]:
        write(root/file,clean(records))
        files[file]=sha(root/file)
    info=dict(sources=len(stats),records=len(used),no_nss=sum(r['no_nss_solution']=='True' for r in stats))
    if stage=='images':
        info.update(status=Counter(r['status'] for r in used),visits=sum(r['wanted'] for r in stats))
        assert info['visits']==len(used)
    elif stage=='filters':
        info.update(masked=sum(r['masked'] for r in stats),measured=sum(r['pc4_cycles'] for r in stats))
    else:
        info.update(status=Counter(r['orbit_status'] for r in stats),
                    ordered=sum(r.get('nested',False) and r['fixed_ordered'] for r in stats))
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=info))
    print(info,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('sample',choices=['main','edge','faint'])
    cli.add_argument('stage',choices=['images','filters','orbits'])
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--ready',action='store_true')
    cli.add_argument('--workers',type=int,default=3)
    run(**vars(cli.parse_args()))
