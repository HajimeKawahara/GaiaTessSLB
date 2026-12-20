"""Dark epoch orbit with all TESS windows assigned a flat astrophysical curve."""
from ensemble import *
def flat(time,p,exposure,oversample,order):
    return jnp.ones_like(time)
ns.primary_curve=flat
run('dark',3500,52869345,1,1,'null')
