"""Calibrate local Gaia DR4 mean BP/RP coefficients in the isolated GaiaXPy environment."""
from pathlib import Path
import sys
import numpy as np
from gaiaxpy import calibrate
from astropy.table import Table,vstack

def run(out,n):
    files=['xp4.vot']+[f'xp4_control_{i:02}.vot' for i in range(0,n,10)]
    t=vstack([Table.read(Path('raw')/f,format='votable') for f in files])
    assert len(set(t['source_id']))==len(t)==1+n and t['source_id'][0]==5583084926455785728
    data={}
    for basis in ['basic','value_added','smooth']:
        a,w=calibrate(t.to_pandas(),sampling=np.arange(330.,1050.,2.),release='dr4',basis_type=basis,save_file=False)
        np.testing.assert_array_equal(a['source_id'],t['source_id'])
        data[basis]=np.stack(a.flux)
        data[basis+'_sd']=np.stack(a.flux_error)
        print(basis,data[basis].shape,data[basis][0,:6],flush=True)
    np.savez(out/'xp4.npz',source_id=np.array(t['source_id']),nm=w,**data)
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else 100)
