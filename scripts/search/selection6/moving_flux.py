"""Can a pulse be measured if a moving object changes brightness?

Use the ephemerides, quality cuts and shifted controls from the constant
brightness check. Remove an independent nuisance flux at every cadence
along the predicted minor-planet track. In a second test project out
both position derivatives too. Keep the target template fixed.
"""
import argparse

import numpy as np
from scripts.pixels.tic52869343 import contrast, mad
from scripts.search.selection3_review import clean
from . import CAT, ROOT, OUT, dump, load, sha
from .catalog import write
from .crossing_images import paths, field_for, folder, quality_check
from .motion import positions, trajectory, BASELINE_DAYS, TRACK_DAYS, CASES
from .prf import calibrate
from .roster import records

MODELS = ('variable', 'derivatives')


def templates(a, file, times, track):
    """Use five exposure subsamples and the same spatial support in both fits."""
    n = len(times)
    def model(xy):
        ctr = np.floor(xy+.5)
        if (ctr < -6).any() or (ctr > 14).any():
            return np.zeros(81)
        return a.model(xy)
    basis = np.zeros((n,3,81))
    for dx in (np.arange(5)-2)*a.cad/5:
        coords = positions(file, a, times+dx, *track)[0]
        for k,pos in enumerate(coords):
            basis[k,0] += model(pos)/5
            for j,step in enumerate(np.eye(2)*.04):
                basis[k,1+j] += (model(pos+step)-model(pos-step))/(5*.08)
    return basis


def weights(P, star, moving, h, base):
    """Project away moving flux at each exposure and a trend per pixel.

    P whitens the noise and removes sky and image motion on each frame.
    G_i is a projector orthogonal to the predicted moving profiles in
    this space. Solve the remaining small block system for the polynomial
    nuisance coefficients in each projected pixel. A polynomial only on
    the stellar flux would leave a changing response to constant pixels.
    """
    u = P@star
    v = moving@P.T
    eye = np.eye(len(u))
    q = np.broadcast_to(eye, (len(h),len(u),len(u))).copy()
    for i,m in enumerate(v):
        if np.any(m):
            _,sigma,right = np.linalg.svd(m,full_matrices=False)
            modes = right[sigma>1.e-10*sigma[0]]
            q[i] -= modes.T@modes
    base = np.linalg.qr(base,mode='reduced')[0]
    gram = np.einsum('nj,nk->jkn',base,base).reshape(-1,len(h))
    d = base.shape[1]
    normal = (gram@q.reshape(len(h),-1)).reshape(d,d,len(u),len(u))
    normal = normal.transpose(0,2,1,3).reshape(d*len(u),-1)
    target = h[:,None]*(q@u)
    rhs = (base.T@target).ravel()
    fit = np.linalg.lstsq(normal,rhs,rcond=1.e-10)[0].reshape(d,-1)
    residual = target - np.einsum('ijk,ik->ij',q,base@fit)
    norm = np.sum(residual**2)
    whole = h-base@(base.T@h)
    fraction = norm/((whole@whole)*(u@u))
    if not 1.e-8 < fraction <= 1.+1.e-8:
        raise ValueError('Unmeasurable after projecting out moving flux')
    W = residual@P/norm
    assert abs(h@(W@star)-1.)<1.e-8 and np.max(abs(base.T@W))<1.e-8
    leak = np.sum(W[:,None,:]*moving,axis=2)
    assert np.max(abs(leak))<1.e-7
    return W, fraction


def offsets(t, local, tc, cadence):
    # Reproduce the time grids and coverage of motion.fit_image exactly.
    near = abs(local-tc)<TRACK_DAYS
    for center in np.arange(t[0]+BASELINE_DAYS,t[-1]-BASELINE_DAYS,max(.06,2*cadence)):
        if abs(center-tc)<=2*BASELINE_DAYS:
            continue
        trial = local-tc+center
        pos = np.searchsorted(t,trial)
        i, j = np.minimum(len(t)-1,pos),np.maximum(pos-1,0)
        ix = np.where(abs(t[i]-trial)<abs(t[j]-trial),i,j)
        valid = abs(t[ix]-trial)<.52*cadence
        if valid[near].all() and np.mean(valid)>=.97:
            yield center, ix


def cohort():
    for r in records(CAT/'crossings.csv'):
        key = f"{r['source_id']}_s{int(r['sector']):04d}_{r['number']}.json"
        yield r, folder(r,int(r['number'])), OUT/'crossings/fits'/key
    for r in records(CAT/'asteroids.csv'):
        num = int(r['number'])
        assert num in CASES
        item = dict(r,sample='primary',center_btjd=r['detection_btjd'],duration_days=r['width'])
        yield item, OUT/'skybot'/CASES[num][0], OUT/'motion'/f'{num}.json'


def check(event, ephem, path, inputs):
    sid = event['source_id']
    ref = load(path)
    assert ref['measurement']['event_id']==event['event_id']
    target, file, _, _ = paths(event)
    field = field_for(event).with_suffix('.csv')
    members = sorted(records(field),key=lambda r:r['source_id']!=sid)
    star = load(target)['match']
    assert members[0]['source_id']==sid==star['source_id']
    c,w = float(event['center_btjd']),float(event['duration_days'])
    a = calibrate(file,members,c,float(star['period_days']),w)
    quality = quality_check(a,file,c,w)
    assert int(event.get('quality_bits',0))==quality['quality_bits']
    num = int(event['number'])
    for p in [target, file, path, field, ephem/f'{num}.json', ephem/f'horizons_{num}.json']:
        name = str(p.relative_to(ROOT))
        inputs[name] = sha(p)
        if p!=path:
            assert inputs[name]==ref['inputs'][name]
    for key,h in a.cal['inputs'].items():
        assert h==ref['inputs'][key]
        inputs[key] = h
    t, y = a.raw
    m,_ = contrast(t,c,a.cad,w,BASELINE_DAYS)
    local = t[m.sl]
    assert np.array_equal(local,ref['time'])
    data = (y-a.ref)*a.units
    modes = templates(a,file,local,trajectory(ephem,num))
    ops = [m.w[:,None]*a.op['prf'][0]]
    ratios = []
    for j in [1,3]:
        op, fraction = weights(a.proj['prf'],a.prf,modes[:,:j],m.h,m.base)
        ops.append(op)
        ratios.append(fraction)
    ops = np.asarray(ops)
    def apply(d):
        return np.einsum('jkl,kl->j',ops,d)
    flux = apply(data[m.sl])
    controls = [(tc,apply(data[ix])) for tc,ix in offsets(t,local,c,a.cad)]
    ts = np.array([q[0] for q in controls])
    null = np.array([q[1] for q in controls])
    assert len(null)==int(event['controls'])>=15
    assert np.allclose(null[:,0],np.asarray(ref['offsets'])[:,2],atol=1.e-6)
    assert np.isclose(flux[0],float(event['target_ppm']))
    # A direct image-space check. Keep an arbitrary moving signal and a
    # known fixed pulse in the *same* data. Neither is retuned in the fit.
    varying = (1+.8*np.sin(53*m.dt))*float(event['moving_ppm'])
    scene = 500*m.h[:,None]*a.prf + varying[:,None]*modes[:,0]
    recovered = apply(data[m.sl]+scene)-flux
    assert np.allclose(recovered[1:],500.,rtol=0,atol=1.e-5)
    out = {k:event[k] for k in ('source_id','tic_id','event_id','sector','number')}
    out.update(quality_bits=quality['quality_bits'],center_btjd=c,duration_days=w,
               controls=len(null),minimum_pixels=float(event['minimum_pixels']),
               target_ppm=flux[0],target_error=mad(null[:,0]),
               constant_ppm=float(event['corrected_ppm']),constant_error=float(event['corrected_error']))
    for i,tag in enumerate(MODELS,1):
        val = flux[i]
        noise = mad(null[:,i])
        assert noise>0
        base = np.median(null[:,i])
        report = dict(ppm=val,error=noise,baseline=base,snr=(val-base)/noise,
                      ge=int(np.sum(null[:,i]>=val)),information=ratios[i-1],injected=recovered[i])
        out.update({tag+'_'+k:v for k,v in report.items()})
    return out, dict(time=ts.tolist(),shifts_ppm=null.tolist())


def run(smoke):
    dest = OUT/'smoke/moving_flux' if smoke else CAT
    dest.mkdir(exist_ok=True,parents=True)
    info = OUT/'moving_flux' if not smoke else dest
    inputs = {str(p.relative_to(ROOT)):sha(p) for p in [CAT/'crossings.csv',CAT/'asteroids.csv']}
    rows, checks = [], {}
    for event, ephem, path in cohort():
        row, ref = check(event,ephem,path,inputs)
        key = row['event_id']
        assert key not in checks
        checks[key] = ref
        rows.append(row)
        print(row['tic_id'],row['number'],'constant',round(row['constant_ppm']),
              *[(tag,round(row[tag+'_ppm']),round(row[tag+'_error']),round(row[tag+'_snr'],2),
                 round(row[tag+'_information'],2)) for tag in MODELS],flush=True)
    path = dest/'moving_flux.csv'
    write(path,clean(rows))
    dump(info/'checks.json',dict(inputs=inputs,checks=checks,table=sha(path)))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true')
    run(parser.parse_args().smoke)
