"""SLB6 dark, pointlike companion (NS-limit) model; frozen WD fit is untouched.

The companion contributes no optical light and no geometrical occultation.
The mass prior is broad, uniform from 0.400001 to 3 solar masses, rather than
the WD grid's upper limit. No NS mass-population or EOS prior is imposed.
Temperatures integrate out because this likelihood does not depend on them.
"""
import numpy as np
from pathlib import Path
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from jax.scipy.special import logsumexp

from joint_slb import jax_model as core
from joint_slb.model import EPOCH, RSUN_AU, GM, AU_KMS
from joint_slb.jax_fit import _event_likelihood
from slc6.data import ROOT, OUT as WD_OUT, TREF, sha, load_data
from slc6.likelihood import (Likelihood as WDLikelihood, SPECS as WD_SPECS,
                            transit_whiten, marginal_gaussian)
from slc6.model import radial_velocity
from scripts.common.source_layout import verify_sources

OUT = WD_OUT.parent/'joint_primary_epochs_ns'
SPECS = {k:v for k,v in WD_SPECS.items() if k not in ('t1', 't2')}
SPECS['m2'] = (1.03, .08, .400001, 3.)
KEYS = list(SPECS)
LOW = jnp.array([v[2] for v in SPECS.values()])
WIDTH = jnp.array([v[3]-v[2] for v in SPECS.values()])
_nominal = jnp.array([v[0] for v in SPECS.values()])
_fraction = (_nominal-LOW)/WIDTH
CENTER = jnp.log(_fraction)-jnp.log1p(-_fraction)
SCALE = jnp.array([v[1] for v in SPECS.values()])/(WIDTH*_fraction*(1-_fraction))


def to_physical(z):
    logit = CENTER+SCALE*jnp.asarray(z)
    values = LOW+WIDTH*jax.nn.sigmoid(logit)
    jac = jnp.sum(jnp.log(WIDTH)+jnp.log(SCALE)+jax.nn.log_sigmoid(logit)+jax.nn.log_sigmoid(-logit))
    return {k:values[i] for i,k in enumerate(KEYS)}, jac


def to_unconstrained(p):
    f = (jnp.array([p[k] for k in KEYS])-LOW)/WIDTH
    return (jnp.log(f)-jnp.log1p(-f)-CENTER)/SCALE


def derived(p):
    a = (GM*(p['m1']+p['m2'])*(p['period']/(2*jnp.pi))**2)**(1/3)
    B = p['m2']/(p['m1']+p['m2'])
    e2 = p['h']**2+p['k']**2
    return dict(a_au=a, B=B, e=core._sqrt_zero(e2),
                K_kms=2*jnp.pi*a*B*jnp.sqrt(1-p['cosi']**2)/p['period']/jnp.sqrt(1-e2)*AU_KMS,
                photocenter_mas=a*B*p['parallax'])


def positions(time, p, d=None):
    if d is None:
        d = derived(p)
    return core.apparent_positions(jnp.asarray(time)-TREF+EPOCH, p, d, light_time=True)


def primary_curve(time, p, exposure=0., oversample=15, order=40):
    t = jnp.asarray(time)
    ex = jnp.broadcast_to(jnp.asarray(exposure), t.shape)
    q, w = core.quadrature(oversample)
    r1, r2 = positions(t[..., None]+ex[..., None]*(q-.5), p)
    rel = r1-r2
    z = core._sqrt_zero(jnp.sum(rel[..., :2]**2, axis=-1))/(p['r1']*RSUN_AU)
    re = core._sqrt_zero(core._LENS_COEFF*p['m2']*jnp.abs(rel[..., 2]))
    sq = jnp.sqrt(p['q1'])
    u1, u2 = 2*sq*p['q2'], sq*(1-2*p['q2'])
    pulse = 2*core.blocked_flux(z, re/p['r1'], u1, u2, order)
    signal = jnp.where(rel[..., 2]>0, pulse, 0.)/(1+p['third_light'])
    return 1+jnp.sum(w*signal, axis=-1)


def photocentre_al(time, theta, p):
    primary, _ = positions(time, p)
    return p['parallax']*(primary[..., 0]*jnp.cos(theta)+primary[..., 1]*jnp.sin(theta))


class Likelihood(WDLikelihood):
    """Same data/covariances/nuisance marginalization, dark-companion predictions."""
    def astrometry_loglikes(self, p):
        predictions = [p['parallax']*self.pf+photocentre_al(
            self.ast_time, self.theta, {**p, 'cosi':sign*p['cosi']}) for sign in (1., -1.)]
        residual = self.ast_y[:, None]-jnp.stack(predictions, axis=-1)
        matrix = jnp.concatenate([residual[self.ast_indices], self.ast_design], axis=-1)
        white, ld = transit_whiten(self.ast_error, self.ast_mask, matrix,
                                  jnp.exp(p['log_astrom_white']), jnp.exp(p['log_astrom_transit']))
        white = white.reshape((-1, matrix.shape[-1]))
        return marginal_gaussian(white[:, :2], white[:, 2:], ld, self.ast_n)

    def components(self, p):
        a = self.phot
        model = primary_curve(a['time'], p, a['exposure'], self.oversample, self.order)
        phot = jnp.sum(jax.vmap(_event_likelihood, in_axes=(0,0,0,0,0,0,None))(
            a['time'], a['flux'], a['error'], self.centers, self.phot_mask, model, p))
        var = self.rv['error']**2+jnp.exp(2*p['log_rv_jitter'])
        residual = self.rv['velocity']-radial_velocity(self.rv['time'], p)
        rv = -.5*jnp.sum(residual**2/var+jnp.log(2*jnp.pi*var))
        al = self.astrometry_loglikes(p)
        return dict(phot=phot, rv=rv, astrometry=logsumexp(al)-jnp.log(2.),
                    negative_cosi_probability=jax.nn.softmax(al)[1], rv_chi2=jnp.sum(residual**2/var))

    def log_prior(self, p):
        primary = jnp.array([p['m1'], p['r1']])
        lp = -.5*jnp.sum(((primary-self.primary_mean[:2])/self.primary_sigma[:2])**2)
        lp -= .5*(p['third_light']/.03)**2
        for key, scale in [('log_rv_jitter',1.), ('log_phot_jitter',.001), ('log_red_amp',.002),
                           ('log_astrom_white',.1), ('log_astrom_transit',.1)]:
            lp += p[key]-.5*(jnp.exp(p[key])/scale)**2
        return lp

    def potential(self, z):
        p, jac = to_physical(z)
        c = self.components(p)
        return -(c['phot']+c['rv']+c['astrometry']+self.log_prior(p)+jac)


def primary_properties(p):
    def refine(_, center):
        delta = 1e-4
        a, b = positions(center+jnp.array([-delta, 0., delta]), p)
        sep = jnp.sum((a[..., :2]-b[..., :2])**2, axis=-1)
        step = .5*delta*(sep[0]-sep[2])/(sep[0]-2*sep[1]+sep[2])
        return center+jnp.clip(step, -.2, .2)
    center = jax.lax.fori_loop(0, 5, refine, jnp.asarray(TREF))
    a, b = positions(center, p)
    impact = jnp.sqrt(jnp.sum((a[:2]-b[:2])**2))/(p['r1']*RSUN_AU)
    return dict(primary_epoch_reference_btjd=center, primary_epoch_cycle_zero_btjd=center-47*p['period'],
                primary_impact_parameter=impact,
                primary_peak_10min_ppm=(primary_curve(center,p,1/144,15)-1)*1e6)


def checked_data():
    """Read the original selection, verify its frozen inputs and WD source closure."""
    import json
    run = json.loads((WD_OUT/'nuts_gpu_primary_epochs_final_summary.json').read_text())
    verify_sources(run['source_sha256'])
    assert sha(WD_OUT/'input_manifest.json') == run['input_manifest_sha256']
    data = load_data(write=False)
    assert data['manifest'] == json.loads((WD_OUT/'input_manifest.json').read_text())
    return data, run


def source_hashes():
    from slc6.run import source_hashes as wd_sources
    return {**wd_sources(), str(Path(__file__).resolve().relative_to(ROOT)):sha(__file__)}
