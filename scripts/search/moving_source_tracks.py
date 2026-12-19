"""Identify coherent motion in time-ordered TESS residual stamps for visual review."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.search.moving_source_review import (CAT, WORK, measure, selections, read, write_table, prior)


def arc(cube, target):
    """Fit the brightest pixels in successive slices. A linear run nominates a review."""
    valid = np.isfinite(cube)
    if not valid.any(axis=(1,2)).all():
        cube=cube.copy()
        cube[~valid.any(axis=(1,2)),0,0]=0
    y,x=np.unravel_index(np.nanargmax(cube.reshape(len(cube),-1),axis=1),cube.shape[1:])
    xy=np.array([x,y]).T
    z=cube-np.nanmedian(cube,axis=(1,2))[:,None,None]
    strength=np.nanmax(z,axis=(1,2))/np.maximum(.0001,1.4826*np.nanmedian(np.abs(z),axis=(1,2)))
    ii,jj=np.triu_indices(9,2)
    v=(xy[jj]-xy[ii])/(jj-ii)[:,None]
    dist=np.linalg.norm(xy[jj]-xy[ii],axis=1)
    good=(dist>=2.5)&(np.linalg.norm(v,axis=1)<=2.7)
    if not good.any():
        return {}
    u=ii[good]
    v=v[good]
    q=np.arange(-4.,5.)
    base=xy[u]+v*(4-u[:,None])
    for _ in range(2):
        delta=xy[None,:,:]-base[:,None,:]-q[None,:,None]*v[:,None,:]
        resid=np.linalg.norm(delta,axis=-1)
        use=(resid<=1.05)&(strength>2.8)
        w=use/np.maximum(1,use.sum(1)[:,None])
        a=w@q
        b=w@xy
        v=(((q-a[:,None])*w)@xy)/np.maximum(.01,((q-a[:,None])**2*w).sum(1)[:,None])
        base=b-a[:,None]*v
    n=use.sum(1)
    left=use.argmax(1)
    right=8-use[:,::-1].argmax(1)
    span=np.linalg.norm(xy[right]-xy[left],axis=1)
    speed=np.linalg.norm(v,axis=1)
    offset=np.linalg.norm(base-target,axis=1)
    # Report residuals about the final least-squares line on the selected frames.
    residuals=xy[None,:,:]-base[:,None,:]-q[None,:,None]*v[:,None,:]
    rms=np.sqrt((np.sum(residuals**2,axis=-1)*w).sum(1))
    peak=(strength*w).sum(1)
    possible=(span>=2.75)&(n>=3)&(speed>.33)&(speed<2.55)&(offset<4.5)&(left<=4)&(right>=4)
    if not possible.any():
        return {}
    score=n+.27*np.minimum(12,peak)+.3*span-1.5*rms-.33*offset
    i=np.argmax(np.where(possible,score,-100.))
    a,b=left[i],right[i]
    return dict(n=int(n[i]),i=int(a+1),j=int(b+1),
                x=int(x[a]),y=int(y[a]),x2=int(x[b]),y2=int(y[b]),span=round(float(span[i]),2),
                speed=round(float(speed[i]),2),offset=round(float(offset[i]),2),
                rms=round(float(rms[i]),3),contrast=round(float(peak[i]),1),score=round(float(score[i]),3))


def test(r):
    key=r['event_id']
    path=WORK/'frames'/(key+'.npz')
    if not path.is_file():
        if not (WORK/'pixels'/(key+'.json')).is_file():
            return
        info=measure(r)
        if not info or not path.is_file():
            return
    with np.load(path) as z:
        result=arc(z['frames'].astype(float),z['target'])
    return dict(event_id=key,**result)


def previous():
    s4=CAT/'selection4/false_positives_v0.2.0.csv'
    if not s4.exists():
        s4=s4.with_name('false_positives.csv')
    ledgers=[CAT/'selection12_singles/review.csv',CAT/'selection3_singles/review.csv',s4]
    return {r['event_id']:r for file in ledgers for r in read(file)}


def candidate(r):
    return (bool(r.get('score')) and float(r['score'])>=8 and int(r['n'])>=5
            and float(r['offset'])<=3 and float(r['span'])>=3.5 and float(r['rms'])<=.7)


def run():
    old=previous()
    rows=selections()
    with ProcessPoolExecutor(8) as pool:
        data=list(pool.map(test,rows,chunksize=50))
    results=[]
    for index,(r,v) in enumerate(zip(rows,data),1):
        if not v: continue
        key=r['event_id']
        known=old.get(key,{})
        v.update(id=f'M{index:05d}',pattern=known.get('pattern',''),selection=r['selection'],tic_id=r['tic_id'],
                 shape=r['shape'],sector=r['sector'],width=float(r['duration_days']),prior=(key in old),archived=(prior(r)/(key+'.npz')).exists(),candidate=candidate(v))
        results.append(v)
    results.sort(key=lambda r:(-r.get('score',0),r['event_id']))
    write_table(WORK/'tracks.csv',results)
    print(len(results),'sequences. Scores by old label or new analysis')
    for t in ('MOVE','TRACK','other','new'):
        sel=[r for r in results if (r['pattern'] if r['pattern'] in ('MOVE','TRACK') else 'other' if r['prior'] else 'new')==t]
        print(t,len(sel),[sum(r.get('score',0)>=k for r in sel) for k in [10,8,6,4,2,1]])
    print('TIC 17592832',[(r['sector'],r.get('span')) for r in results if r['tic_id']=='17592832'])


if __name__=='__main__':
    run()
