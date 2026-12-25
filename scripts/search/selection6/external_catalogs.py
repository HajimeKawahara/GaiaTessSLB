"""Lookup and sampling-time metadata from LAMOST DR12 and RAVE DR6.

The DR12 queries contain only public positions. Each search has 61
positions. Inspect the older release in parallel to identify duplicates.
Use DATE-OBS in the public LRS headers as the representative time and
retain the reported observing interval for a time-sensitivity check.
"""
import argparse
import csv
import gzip
import io
from time import sleep

from astropy.io import fits
import requests

from . import CAT,load,dump,sha
from .external_visits import DATA,URL,inputs

SITE='https://www.lamost.org/dr12/v2.0/'
SHARED='obsid obsdate lmjd mjd planid ra dec gaia_source_id gaia_g_mean_mag offsets fibermask'.split()
COLS={'combined':SHARED+'snrg snrr rv rv_err teff logg feh'.split(),
      'med_combined':SHARED+'mobsid band lmjm snr coadd rv_br1 rv_br1_err rv_br_flag rv_b1 rv_b1_err rv_r1 rv_r1_err'.split()}


def query(stars,mode):
    assert len(stars)<=100
    pos='\n'.join(f"{float(r['ra']):.10f},{float(r['dec']):.10f},8" for r in stars)
    return {'pos.type':'proximity','pos.radecTextarea':pos,'pos.defaultRadius':'8','output.fmt':'csv',
            'showcol':[mode+'.'+k for k in COLS[mode]]}


def decode(body,stars,mode):
    source=csv.DictReader(io.StringIO(body.decode('utf-8-sig')))
    assert set(COLS[mode])<=set(source.fieldnames)
    data=list(source)
    assert len(data)<10000
    for r in data:
        i=int(r['input_line'])
        assert 1<=i<=len(stars)
        q=stars[i-1]
        assert 0.<=float(r['dist_arcsec'])<=8.001
        for key in ['ra','dec']:
            assert abs(float(q[key])-float(r['input_'+key]))<1.e-8
        assert r['obsid'].isdigit() and None not in r and None not in r.values()
        r.update(source_id=q['source_id'],tic_id=q['tic_id'])
    return data


def store(path,body,request):
    assert not path.exists() and not path.with_suffix('.json').exists()
    with path.open('xb') as f:
        f.write(body)
    dump(path.with_suffix('.json'),dict(query=request,digest=sha(path)))


def catalog(stars,mode,fetch=False):
    p=DATA/('dr12_'+mode+'.csv')
    q=query(stars,mode)
    if not p.exists() and fetch:
        with requests.Session() as client:
            page=client.get(SITE+('search' if mode=='combined' else 'medcas/search'),timeout=(15,90))
            page.raise_for_status()
            req=client.post(SITE+'table/'+mode+'/q',data=q,headers={'Referer':page.url},timeout=(20,180))
            req.raise_for_status()
        decode(req.content,stars,mode)
        store(p,req.content,q)
    m=load(p.with_suffix('.json'))
    assert q==m['query'] and sha(p)==m['digest']
    return p,decode(p.read_bytes(),stars,mode)


def verify(body,obs,medium=False):
    with fits.open(io.BytesIO(body)) as hdus:
        h=hdus[0].header
        assert int(h['OBSID'])==int(obs)
        assert 'FLUX' in hdus[1].columns.names
        if medium:
            assert len(hdus)>=3
        else:
            assert 'DATE-OBS' in h
    return h


def spectrum(obs,fetch=False,medium=False):
    assert str(obs).isdigit()
    tag='mrs' if medium else 'lrs'
    prefix='med' if medium else ''
    dest=DATA/f'dr12_{tag}_{obs}.fits'
    if not dest.is_file() and fetch:
        sleep(5.)
        res=requests.get(SITE+prefix+'spectrum/fits/'+str(obs),timeout=(15,90))
        res.raise_for_status()
        body=res.content
        if body.startswith(b'\x1f\x8b'):
            body=gzip.decompress(body)
        verify(body,obs,medium)
        with dest.open('xb') as handle:
            handle.write(body)
    return dest,verify(dest.read_bytes(),obs,medium)


def rave_query(visits):
    obs=sorted({r['ObsID'] for r in visits if r['catalog']=='III/283/ravedr6'})
    assert obs and len(obs)<100
    q={'-source':'III/283/ravedr6','ObsID':'=,'+','.join(obs),'-out.max':100,
       '-out':'ObsID,RAJ2000,DEJ2000,HRV,e_HRV,Obs.date,Obs.st,Obs.end,Exp'}
    return q,obs


def rave_rows(payload,obs):
    seq=[s for s in payload.decode('utf-8-sig').splitlines() if s.strip() and not s.startswith('#')]
    labels=seq[0].split('\t')
    assert labels[0]=='ObsID' and seq[2].startswith('---')
    items=[dict(zip(labels,[k.strip() for k in line.split('\t')],strict=True)) for line in seq[3:]]
    assert sorted(r['ObsID'] for r in items)==obs
    return {q['ObsID']:q for q in items}


def times(visits,fetch=False):
    path=DATA/'rave_times.tsv'
    q,obs=rave_query(visits)
    if not path.exists() and fetch:
        r=requests.get(URL,params=q,timeout=(20,100))
        r.raise_for_status()
        rave_rows(r.content,obs)
        store(path,r.content,q)
    m=load(path.with_suffix('.json'))
    assert m['query']==q and sha(path)==m['digest']
    return path,rave_rows(path.read_bytes(),obs)


def run(rave,spectra):
    stars=inputs({})
    if rave:
        with gzip.open(CAT/'external_visits.csv.gz','rt') as f:
            visits=list(csv.DictReader(f))
        path,rows=times(visits,True)
        print('RAVE',len(rows))
        return
    for mode in COLS:
        path,data=catalog(stars,mode,True)
        print(mode,len(data),len({q['source_id'] for q in data}),flush=True)
        if mode!='combined' and spectra:
            for obs in sorted({q['obsid'] for q in data}):
                _,h=spectrum(obs,True,True)
                print(obs,h.get('DATE-OBS'),h.get('FIB_MASK'),h.get('HELIO'),flush=True)
        if mode=='combined' and spectra:
            for obs in sorted({q['obsid'] for q in data}):
                _,h=spectrum(obs,True)
                print(obs,h['DATE-OBS'],h.get('FIB_MASK'),h.get('HELIO'),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--rave',action='store_true')
    cli.add_argument('--spectra',action='store_true')
    run(**vars(cli.parse_args()))
