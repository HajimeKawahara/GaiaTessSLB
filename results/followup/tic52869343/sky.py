"""Localize the common brightening in sky coordinates."""
from pixels import *
import csv

def stack():
    cache={}
    rows=[]
    for path in sorted(Path('pixels').glob('*.npz')):
        r=dict(np.load(path))
        s=int(r['s'])
        if s not in cache:
            t,a,f,ref,J,cat=setup(s)
            cache[s]=f
        f=cache[s]
        rows.append((r,f))
    def loc(r,f,offset):
        shape=f.prf.locate(*(r['ref']+np.linalg.solve(r['J'],offset)),(9,9))
        return f.project(shape.ravel()/r['noise'])
    selected=[(r,f) for r,f in rows if r['sign']>0]
    def amplitude(r,f):
        y=f.project(r['diff'].ravel()/r['noise'])
        p=loc(r,f,[0,0])
        return y@p/(p@p)/(r['target'].sum())
    def fit(selected):
        origin=[];observations=[];controls=[]
        for r,f in selected:
            q=loc(r,f,[0,0])
            # Normalize by the scatter in fixed-position mock windows.
            sd=r['amp_std']
            factor=np.linalg.norm(q)*r['target'].sum()*sd
            origin.append(factor)
            observations.append(f.project(r['diff'].ravel()/r['noise'])/factor)
            controls.append([f.project(m.ravel()/r['noise'])/factor for m in r['controls']])
        Y=np.stack(observations)
        def design(delta):
            return np.stack([loc(r,f,delta)*r['target'].sum()/factor for (r,f),factor in zip(selected,origin)])
        def score(delta,y=Y):
            q=design(delta)
            return np.sum(q*y)/np.linalg.norm(q)
        p=design([0,0])
        weights=(p*p).sum()
        amp=score([0,0])/np.sqrt(weights)
        def best(image):
            result=minimize(lambda x:-score(x,image),[0,0],method='Powell',bounds=[(-23,23)]*2,options={'xtol':.02,'ftol':1.e-6})
            return result.x
        offset=best(Y)
        ctrls=np.array(controls).transpose(1,0,2)
        mock=np.array([best(y+amp*p) for y in ctrls])
        return dict(n=len(selected),offset=offset.tolist(),amp=amp,formal_err=weights**-.5,
                    empirical_err=robust_sigma([np.sum(p*y)/weights for y in ctrls]),
                    mock16_50_84=np.percentile(mock,[16,50,84],axis=0).tolist(),
                    mock68_radius=np.percentile(np.linalg.norm(mock,axis=1),68),
                    score=score([0,0]),best_score=score(offset),
                    nearest_score=score([8.65,4.45]),bright_score=score([15.4,22.7]),
                    tail=(1+int(sum(np.linalg.norm(mock,axis=1)>=np.linalg.norm(offset))))/68)
    result={}
    for label,sel in [('all',selected),('early',[(r,f) for r,f in selected if r['s']<100]),('late',[(r,f) for r,f in selected if r['s']>100])]:
        result[label]=fit(sel)
        print(label,result[label],flush=True)
    with open('centroids.csv','w') as out:
        wr=csv.writer(out)
        wr.writerow(['sector','cycle','sign','center','delta_E_arcsec','delta_N_arcsec','tail','boundary','success','forced_ppm','control_scatter_ppm','mock_boundary','mock_failed'])
        for r,f in rows:
            wr.writerow([r['s'],r['cycle'],r['sign'],r['c'],*r['offset'],r['tail'],r['boundary'],r['success'],r['amp'],r['amp_std'],int(sum(r['tests'][:,1])),int(sum(1-r['tests'][:,2]))])
    Path('stack.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':stack()
