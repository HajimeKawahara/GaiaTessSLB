"""Check recovery at the newly supported cadence and duration boundaries."""
import json
import numpy as np
from scripts.common.pulse_search import search,template,DURATIONS
from scripts.search.finish_sample import OUT


def main():
    rows=[]
    for seed,duration,cadence in [(801,.04,1/144),(802,.32,1/48),(803,1.3532,1/48)]:
        rng=np.random.default_rng(seed)
        time=np.arange(0,20,cadence)+.0017
        center=10.163;amplitude=1500.;noise=100.
        flux=rng.normal(0,noise*1e-6,len(time))+amplitude*1e-6*template(time,center,duration)
        durations=np.unique(np.append(DURATIONS,duration))
        events,_=search(time,flux,durations=durations,bin_days=cadence)
        near=[e for e in events if e['sign']==1 and abs(e['center_btjd']-center)<duration/2 and e['score']>=6]
        assert near,('Pulse not recovered',duration)
        event=max(near,key=lambda e:e['score'])
        # Recovery timing is limited by both the grid and noisy pulse edges.
        tolerance=max(cadence,.05*duration)
        assert abs(event['center_btjd']-center)<tolerance
        assert abs(event['amplitude_ppm']/amplitude-1)<.3
        rows.append({'seed':seed,'duration_days':duration,'bin_days':cadence,'injected_amplitude_ppm':amplitude,
            'white_noise_ppm':noise,'recovered':True,'center_tolerance_days':tolerance,'center_error_days':event['center_btjd']-center,
            'recovered_amplitude_ppm':event['amplitude_ppm'],'score':event['score']})
    result={'scope':'Implementation checks in controlled white noise, not survey completeness or upstream pipeline attenuation.',
        'tests':rows,'passed':True}
    (OUT/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
