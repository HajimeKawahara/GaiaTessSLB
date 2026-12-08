"""SLB6 primary + secondary PDCSAP and Gaia epochs, with DA WD spectra.

The adopted primary-only implementation and its input manifest remain frozen.
The secondary selection uses time coverage only, at half-period ephemerides.
"""
import json
import numpy as np
import jax
import jax.numpy as jnp
from astropy.constants import G, M_sun, R_sun
from jaxoplanet.core.limb_dark import light_curve as transit
from joint_slb import jax_model as core, jax_fit
from joint_slb.data import _native, _bin
from joint_slb.model import RSUN_AU
from slb5_epochs.data import save
from slb5_epochs.model import surface_flux
from . import data as primary_data, model as primary_model, likelihood as primary_like
from .kepler import positions as phot_positions

ROOT = primary_data.ROOT
TREF = primary_data.TREF
ATMOSPHERE_GRID = ROOT/'results/full_sample/candidate_272090787/epoch_refit_20261208/atmosphere_band_grid.npz'


def load_data(out=None):
    data = primary_data.load_data(write=False)
    phot = data['phot'].copy()
    manifest = data['manifest']
    primary_count = len(phot)
    audit = []
    for path in sorted((primary_data.BASE.parent/'sectors').glob(primary_data.SID+'_*.json')):
        item = json.loads(path.read_text())
        if not item.get('complete'):
            continue
        row = item['sector']
        if row['provenance'] not in ['SPOC', 'TESS-SPOC']:
            continue
        assert primary_data.sha(ROOT/row['path']) == row['sha256']
        t, f, err, cadence, meta = _native(row)
        assert meta['column'] == 'PDCSAP_FLUX' and meta['error_column'] == 'PDCSAP_FLUX_ERR'
        first = int(np.floor((t.min()-primary_data.T_SEARCH)/primary_data.P_SEARCH-.5))
        last = int(np.ceil((t.max()-primary_data.T_SEARCH)/primary_data.P_SEARCH-.5))
        for cycle in range(first, last+1):
            center = primary_data.T_SEARCH+(cycle+.5)*primary_data.P_SEARCH
            selected = abs(t-center) < 1.
            if selected.sum() < 30:
                continue
            tt, ff, ee = t[selected], f[selected], err[selected]
            inside = abs(tt-center) < .14
            accepted = (inside.sum() >= .6*.28/cadence and
                        np.diff(tt[inside]).max(initial=0) <= max(.04, 2.5*cadence) and
                        np.sum(tt<center-.25) >= 10 and np.sum(tt>center+.25) >= 10)
            audit.append(dict(sector=int(row['sector']), cycle=cycle, center=center,
                              central_count=int(inside.sum()), accepted=bool(accepted)))
            if not accepted:
                continue
            assert np.all(np.isfinite(ee) & (ee > 0))
            bt, bf, be, exposure, counts = _bin(tt, ff, ee, cadence, 10.)
            if len(bt) < 20:
                audit[-1]['accepted'] = False
                continue
            phot.append(dict(time=bt, flux=bf, error=be, exposure=exposure,
                             native_count=counts.astype(int), sector=int(row['sector']), cycle=cycle,
                             kind='secondary', center=center, provenance=row['provenance'],
                             path=row['path'], **meta))
            manifest['files'][row['path']] = row['sha256']
    phot.sort(key=lambda e:e['center'])
    assert len({(e['sector'],e['cycle'],e['kind']) for e in phot}) == len(phot)
    for sector in {e['sector'] for e in phot}:
        times = np.concatenate([e['time'] for e in phot if e['sector']==sector])
        assert len(np.unique(times)) == len(times), 'Repeated photometric exposure'
    manifest['files'][str(ATMOSPHERE_GRID.relative_to(ROOT))] = primary_data.sha(ATMOSPHERE_GRID)
    manifest.update(phot_event_count=len(phot), primary_count=primary_count,
                    secondary_count=len(phot)-primary_count, phot_points=sum(len(e['time']) for e in phot),
                    events=[{k:e[k] for k in ['sector','cycle','center','kind','path']} |
                            {'points':len(e['time'])} for e in phot], secondary_coverage_audit=audit,
                    photometry='QUALITY=0 native PDCSAP with original errors; 10-minute bins, +/-1 d primary and secondary windows. No clipping, detrending, or flux-based event selection. Primary windows unchanged.',
                    secondary_selection='Fixed search ephemeris at phase 0.5; same +/-0.14 d central coverage and two-sided baseline cuts as the primary fit and SLB5. Eclipse timing is inferred from the shared orbit, not fixed to phase 0.5.')
    data['phot'] = phot
    if out is not None:
        path = out/'input_manifest.json'
        if path.exists():
            assert json.loads(path.read_text()) == manifest, 'Frozen input selection changed'
        else:
            save(path, manifest)
    return data


def derived(p, atmosphere='DA'):
    d = primary_model.derived(p)
    rw = d['rwd_solar']
    logg = jnp.log10((G*M_sun/R_sun**2).cgs.value*p['m2']/rw**2)
    ft = (rw/p['r1'])**2*surface_flux(p['t2'], logg, 'TESS', atmosphere)/core.surface_photon_flux(p['t1'], 'TESS')
    fg = (rw/p['r1'])**2*surface_flux(p['t2'], logg, 'G', atmosphere)/core.surface_photon_flux(p['t1'], 'G')
    d.update(logg_wd=logg, f_tess=ft, f_g=fg, beta_g=fg/(1+fg),
             photocenter_mas=d['a_au']*(d['B']-fg/(1+fg))*p['parallax'],
             secondary_depth_ppm=1e6*ft/(1+ft)/(1+p['third_light']))
    return d


def light_curve(time, p, exposure=0., oversample=15, order=40, atmosphere='DA', components=False):
    t = jnp.asarray(time); ex = jnp.broadcast_to(jnp.asarray(exposure), t.shape)
    q, w = core.quadrature(oversample)
    d = derived(p, atmosphere)
    r1, r2 = phot_positions(t[...,None]+ex[...,None]*(q-.5), p, d)
    rel = r1-r2
    z = core._sqrt_zero(jnp.sum(rel[...,:2]**2,axis=-1))/(p['r1']*RSUN_AU)
    re = core._sqrt_zero(core._LENS_COEFF*p['m2']*jnp.abs(rel[...,2]))
    sq = jnp.sqrt(p['q1']); u1 = 2*sq*p['q2']; u2 = sq*(1-2*p['q2'])
    ratio = d['rwd_solar']/p['r1']
    lens = 2*core.blocked_flux(z,re/p['r1'],u1,u2,order)
    shadow = -core.blocked_flux(z,ratio,u1,u2,order)
    secondary = d['f_tess']*jnp.clip(transit(jnp.zeros(0),z,ratio,order=order)/ratio**2,-1,0)
    denominator = (1+d['f_tess'])*(1+p['third_light'])
    front = rel[...,2] > 0
    parts = [jnp.sum(w*jnp.where(front,x,0.)/denominator,axis=-1) for x in [lens,shadow]]
    parts.append(jnp.sum(w*jnp.where(front,0.,secondary)/denominator,axis=-1))
    return tuple(parts) if components else 1+sum(parts)


def photocentre_al(time, theta, p, atmosphere='DA'):
    d = derived(p, atmosphere)
    r1, r2 = primary_model.positions(time,p,d)
    center = ((1-d['beta_g'])*r1+d['beta_g']*r2)*p['parallax']
    return center[...,0]*jnp.cos(theta)+center[...,1]*jnp.sin(theta)


class Transform:
    specs = primary_like.SPECS
    keys = primary_like.KEYS
    physical = staticmethod(primary_like.to_physical)
    unconstrained = staticmethod(primary_like.to_unconstrained)

    def initial(self):
        with np.load(primary_data.OUT/'nuts_gpu_primary_epochs_final_samples.npz') as a:
            p = {k:float(np.median(a[k])) for k in self.keys}
        # Avoid an atmosphere-grid knot when checking centered derivatives.
        p['t2'] = 10237.
        return p


class Likelihood(primary_like.Likelihood):
    def __init__(self, data, atmosphere='DA', oversample=15, order=40):
        super().__init__(data,oversample,order)
        self.atmosphere = atmosphere
        self.transform = Transform()
        self.secondary = jnp.array([e['kind']=='secondary' for e in data['phot']])

    def astrometry_loglikes(self,p):
        predictions = [p['parallax']*self.pf+photocentre_al(self.ast_time,self.theta,
                       {**p,'cosi':sign*p['cosi']},self.atmosphere) for sign in [1.,-1.]]
        residual = self.ast_y[:,None]-jnp.stack(predictions,axis=-1)
        matrix = jnp.concatenate([residual[self.ast_indices],self.ast_design],axis=-1)
        white,ld = primary_like.transit_whiten(self.ast_error,self.ast_mask,matrix,
                    jnp.exp(p['log_astrom_white']),jnp.exp(p['log_astrom_transit']))
        white = white.reshape((-1,matrix.shape[-1]))
        return primary_like.marginal_gaussian(white[:,:2],white[:,2:],ld,self.ast_n)

    def phot_loglikes(self,p):
        a = self.phot
        curve = light_curve(a['time'],p,a['exposure'],self.oversample,self.order,self.atmosphere)
        return jax.vmap(jax_fit._event_likelihood,in_axes=(0,0,0,0,0,0,None))(
            a['time'],a['flux'],a['error'],self.centers,self.phot_mask,curve,p)

    def components(self,p):
        phot = self.phot_loglikes(p)
        var = self.rv['error']**2+jnp.exp(2*p['log_rv_jitter'])
        residual = self.rv['velocity']-primary_model.radial_velocity(self.rv['time'],p)
        rv = -.5*jnp.sum(residual**2/var+jnp.log(2*jnp.pi*var))
        al = self.astrometry_loglikes(p)
        return dict(phot=jnp.sum(phot),rv=rv,astrometry=jax.scipy.special.logsumexp(al)-jnp.log(2.),
                    negative_cosi_probability=jax.nn.softmax(al)[1],rv_chi2=jnp.sum(residual**2/var),
                    phot_primary=jnp.sum(jnp.where(self.secondary,0.,phot)),
                    phot_secondary=jnp.sum(jnp.where(self.secondary,phot,0.)))
