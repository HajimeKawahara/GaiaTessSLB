"""Light-curve model of a self-lensing binary: finite-source, limb-darkened lensing by a point lens with an opaque disc
(the white dwarf) that crosses a much larger star, and the occultation of the white dwarf half an orbit later.

Units: lengths in stellar radii R1.  rho = R_E/R1 (Einstein radius), rwd = R_WD/R1, z = sky-projected separation of the centres.
Quadratic limb darkening I(mu) = 1 - u1(1-mu) - u2(1-mu)^2, <I> = 1 - u1/3 - u2/6.

Physics (Agol 2003, ApJ 594, 449; Kruse & Agol 2014, Science 344, 275; Witt & Mao 1994):
 * point-lens magnification of a source element at distance u (in R_E) from the lens: A = (u^2+2)/(u sqrt(u^2+4)),
   outer image A+ = (A+1)/2 at theta+ = (u + sqrt(u^2+4))/2, inner image A- = (A-1)/2 at theta- = (sqrt(u^2+4) - u)/2;
 * an opaque lens of radius rwd < rho hides the inner image when theta- < rwd/rho, i.e. for u > u_c = rho/rwd - rwd/rho;
 * net fractional flux change = (1/(pi <I>)) Int [A+(u) - 1 + A-(u) H(u_c - u)] I(beta) d^2beta  over the stellar disc.
   For rho << 1 and the lens well inside the disc this tends to K I(z)/<I> with K = 2 rho^2 - rwd^2 (Agol 2003).
The integral is done exactly in polar coordinates centred on the lens (integrand regular at u = 0) and tabulated for speed:
because I(mu) is a quadratic polynomial in mu, three basis tables (moments mu^0, mu^1, mu^2) suffice for any (u1, u2).
An independent image-plane integration of the lens equation (inverse ray shooting on a polar grid) is in
image_plane_excess(); tests are in s06_model_tests.py.

Orbit: transit convention with omega of the visible star; the lens (WD) is in front at true anomaly f = pi/2 - omega.
Event geometry is linearised around each conjunction (straight chord at constant sky velocity; for a 5-h event in an
80-d orbit the error in z is 2e-4 R1, i.e. about 2 s, checked against a full Kepler solution in s06_model_tests.py).
"""
import numpy as np

_GL = {}


def _gl(n):
    if n not in _GL:
        _GL[n] = np.polynomial.legendre.leggauss(n)
    return _GL[n]


def ld_norm(u1, u2):
    return 1.0 - u1 / 3.0 - u2 / 6.0


def ld_profile(z, u1, u2):
    """I(z)/<I> inside the disc, 0 outside."""
    z = np.asarray(z, float)
    mu = np.sqrt(np.clip(1.0 - z * z, 0.0, 1.0))
    return np.where(z < 1.0, 1.0 - u1 * (1 - mu) - u2 * (1 - mu) ** 2, 0.0) / ld_norm(u1, u2)


# ----------------------------------------------------------------------------------------------------------------------
# exact source-plane integration
def _kern_u(u, uc):
    """[A+(u) - 1 + A-(u) H(uc - u)] * u   (regular at u -> 0, where it tends to 1)."""
    am1u = (u * u + 2.0) / np.sqrt(u * u + 4.0) - u          # (A - 1) u
    return np.where(u < uc, am1u, 0.5 * am1u)


def basis_excess(z, rho, rwd, nphi=1440, nr=64):
    """Moments E_k(z) = (1/pi) Int K_net(|beta - z|/rho) mu(beta)^k d^2beta, k = 0, 1, 2, for lens offsets z (array).
    Net fractional flux change for quadratic LD = [(1-u1-u2) E_0 + (u1+2 u2) E_1 - u2 E_2] / <I>.
    Radial integration: Gauss-Legendre in the angle variable of a cosine substitution on each of the sub-intervals
    [s1, u_c rho, 8 rho, 40 rho, s2] (removes the square-root behaviour of mu at the limb); azimuth: midpoint rule over the
    range of directions that hit the disc (cosine substitution when the lens is outside or within 0.2 of the limb)."""
    z = np.atleast_1d(np.asarray(z, float))
    uc = (rho / rwd - rwd / rho) if rwd > 0 else np.inf
    if uc <= 0:
        raise ValueError("model requires rwd < rho")
    xg, wg = _gl(nr)
    th = 0.5 * np.pi * (xg + 1.0); wth = 0.5 * np.pi * wg          # theta in (0, pi)
    cth, sth = np.cos(th), np.sin(th)
    out = np.zeros((3, len(z)))
    for i, zz in enumerate(z):
        if zz >= 1.0:
            # directions that hit the disc: |phi - pi| < asin(1/zz); substitution phi = pi + pm sin(psi), psi in (-pi/2, pi/2)
            pm = np.arcsin(min(1.0 / zz, 1.0))
            xg2, wg2 = _gl(nphi // 2)
            psi = 0.5 * np.pi * xg2
            phi = np.pi + pm * np.sin(psi); wphi = 0.5 * np.pi * wg2 * pm * np.cos(psi)
        elif zz > 0.8:
            # lens inside but close to the limb: concentrate nodes around phi = 0 (nearest limb) with a smooth periodic map
            n = nphi
            tt = (np.arange(n) + 0.5) * 2 * np.pi / n - np.pi
            al = 0.85
            phi = tt - al * np.sin(tt); wphi = (1 - al * np.cos(tt)) * 2 * np.pi / n
        else:
            n = nphi
            phi = (np.arange(n) + 0.5) * 2 * np.pi / n; wphi = np.full(n, 2 * np.pi / n)
        cph = np.cos(phi)
        disc = 1.0 - zz * zz * (1.0 - cph * cph)                  # = (z cos phi)^2 - (z^2 - 1)
        ok = disc > 0
        sq = np.sqrt(np.where(ok, disc, 0.0))
        s1 = np.clip(-zz * cph - sq, 0.0, None); s2 = np.clip(-zz * cph + sq, 0.0, None)
        ok &= s2 > s1
        tot = np.zeros(3)
        brk = [uc * rho, 8.0 * rho, 40.0 * rho]
        edges = [s1] + [np.clip(b, s1, s2) for b in brk] + [s2]
        for a, b in zip(edges[:-1], edges[1:]):
            half = 0.5 * (b - a); mid = 0.5 * (b + a)
            s = mid[:, None] - half[:, None] * cth[None, :]
            jac = half[:, None] * sth[None, :] * wth[None, :]
            r2 = zz * zz + s * s + 2.0 * zz * s * cph[:, None]
            mu = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
            kk = _kern_u(s / rho, uc) * rho * jac * (wphi * ok)[:, None]      # K_net(u) s ds dphi
            tot[0] += kk.sum(); tot[1] += (kk * mu).sum(); tot[2] += (kk * mu * mu).sum()
        out[:, i] = tot / np.pi
    return out


def exact_excess(z, rho, rwd, u1, u2, **kw):
    """Exact net fractional flux change (lensing minus occultation by the lens disc), source-plane integration."""
    E = basis_excess(z, rho, rwd, **kw)
    return ((1 - u1 - u2) * E[0] + (u1 + 2 * u2) * E[1] - u2 * E[2]) / ld_norm(u1, u2)


# ----------------------------------------------------------------------------------------------------------------------
# independent check: image-plane integration of the lens equation (inverse ray shooting on a polar grid about the lens)
def image_plane_excess(z, rho, rwd, u1, u2, nphi=4000, nr=300):
    """F_lensed/F_0 - 1 from Int I(beta(theta)) d^2theta over the image plane outside the opaque lens disc, where
    beta = theta (1 - rho^2/|theta|^2) is the point-lens equation.  For each direction phi from the lens the outer images
    occupy r in [r+(s1), r+(s2)] and the inner images (of sources on the opposite side, direction phi + pi) occupy
    r in [r-(s2'), r-(s1')], clipped at r > rwd; s1, s2 are the distances from the lens to the stellar limb along the ray."""
    z = np.atleast_1d(np.asarray(z, float))
    xg, wg = _gl(nr)
    th = 0.5 * np.pi * (xg + 1.0); wth = 0.5 * np.pi * wg
    cth, sth = np.cos(th), np.sin(th)
    F0 = np.pi * ld_norm(u1, u2)
    out = np.zeros(len(z))

    def inten(r2):
        mu = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
        return np.where(r2 < 1.0, 1 - u1 * (1 - mu) - u2 * (1 - mu) ** 2, 0.0)

    for i, zz in enumerate(z):
        if zz >= 1.0:
            pm = np.arcsin(min(1.0 / zz, 1.0))
            xg2, wg2 = _gl(nphi // 2)
            psi = 0.5 * np.pi * xg2
            phi = np.pi + pm * np.sin(psi); wphi = 0.5 * np.pi * wg2 * pm * np.cos(psi)
        else:
            tt = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi - np.pi
            al = 0.85 if zz > 0.8 else 0.0
            phi = tt - al * np.sin(tt); wphi = (1 - al * np.cos(tt)) * 2 * np.pi / nphi
        cph = np.cos(phi)
        disc = 1.0 - zz * zz * (1.0 - cph * cph)
        ok = disc > 0
        sq = np.sqrt(np.where(ok, disc, 0.0))
        s1 = np.clip(-zz * cph - sq, 0.0, None); s2 = np.clip(-zz * cph + sq, 0.0, None)
        ok &= s2 > s1
        tot = 0.0
        unl = 0.0
        for sign in (+1, -1):
            # image radius for a source at distance s along the ray: r = (sqrt(s^2 + 4 rho^2) + sign*s)/2
            ra = 0.5 * (np.sqrt(s1 * s1 + 4 * rho * rho) + sign * s1)
            rb = 0.5 * (np.sqrt(s2 * s2 + 4 * rho * rho) + sign * s2)
            lo = np.minimum(ra, rb); hi = np.maximum(ra, rb)
            if sign < 0:
                lo = np.maximum(lo, rwd); hi = np.maximum(hi, lo)       # opaque lens disc hides r < rwd
            else:
                lo = np.maximum(lo, rwd)
            # split each radial range near the Einstein ring for accuracy
            brk = [np.clip(rho * f, lo, hi) for f in ((1.0 + 8.0, 1.0 + 40.0) if sign > 0 else (0.5, 0.9))]
            edges = [lo] + brk + [hi]
            for a, b in zip(edges[:-1], edges[1:]):
                half = 0.5 * (b - a); mid = 0.5 * (b + a)
                r = mid[:, None] - half[:, None] * cth[None, :]
                jac = half[:, None] * sth[None, :] * wth[None, :]
                s = np.abs(r - rho * rho / r)                             # lens equation: |beta| measured from the lens
                r2 = zz * zz + s * s + 2.0 * zz * s * cph[:, None]         # source point lies along the same ray (direction phi)
                tot += (inten(r2) * r * jac * (wphi * ok)[:, None]).sum()
        # unlensed flux with the same quadrature (cancels most of the discretisation error)
        half = 0.5 * (s2 - s1); mid = 0.5 * (s2 + s1)
        s = mid[:, None] - half[:, None] * cth[None, :]
        jac = half[:, None] * sth[None, :] * wth[None, :]
        r2 = zz * zz + s * s + 2.0 * zz * s * cph[:, None]
        unl = (inten(r2) * s * jac * (wphi * ok)[:, None]).sum()
        out[i] = (tot - unl) / F0
    return out


# ----------------------------------------------------------------------------------------------------------------------
# tabulated fast model
class PulseTable:
    """S_k(z; rho) = E_k / K with K = 2 rho^2 - rwd^2 and rwd = w * rho (w fixed), on a z grid refined at the limb,
    for a set of rho values; linear interpolation in rho and z."""

    def __init__(self, w=0.58, rhos=None, nphi=720, nr=48, cache=None):
        self.w = float(w)
        self.rhos = np.array([0.016, 0.019, 0.022, 0.025, 0.028, 0.032]) if rhos is None else np.asarray(rhos, float)
        rmax = self.rhos.max()
        x = np.linspace(0, 1, 60) ** 0.5                       # sqrt spacing: denser towards the limb
        zin = 1 - (1 - x)                                       # 0..1
        zin = np.sort(np.unique(np.r_[np.linspace(0, 1 - 12 * rmax, 60), 1 - rmax * np.linspace(12, 0.05, 150)]))
        zout = 1 + rmax * np.r_[np.linspace(0.0, 6, 80), np.linspace(6, 60, 60)[1:]]
        self.z = np.unique(np.r_[zin, zout])
        if cache is not None:
            try:
                from astropy.io import fits
                with fits.open(cache) as h:
                    ok = (abs(h[0].header["W"] - self.w) < 1e-9 and h[1].data.shape == (len(self.rhos), 3, len(self.z))
                          and np.allclose(h[2].data, self.z) and np.allclose(h[3].data, self.rhos))
                    if ok:
                        self.S = np.array(h[1].data, float)
                        return
            except Exception:
                pass
        self.S = np.zeros((len(self.rhos), 3, len(self.z)))
        for j, r in enumerate(self.rhos):
            K = (2 - self.w ** 2) * r * r
            self.S[j] = basis_excess(self.z, r, self.w * r, nphi=nphi, nr=nr) / K
        if cache is not None:
            from astropy.io import fits
            hd = fits.Header(); hd["W"] = self.w
            fits.HDUList([fits.PrimaryHDU(header=hd), fits.ImageHDU(self.S), fits.ImageHDU(self.z), fits.ImageHDU(self.rhos)]).writeto(cache, overwrite=True)

    def shape(self, z, K, u1, u2):
        """Net fractional flux change / K at separations z (array) for amplitude parameter K (sets rho)."""
        rho = np.sqrt(max(K, 1e-12) / (2 - self.w ** 2))
        rho = min(max(rho, self.rhos[0]), self.rhos[-1])
        j = int(np.clip(np.searchsorted(self.rhos, rho) - 1, 0, len(self.rhos) - 2))
        f = (rho - self.rhos[j]) / (self.rhos[j + 1] - self.rhos[j])
        c = np.array([1 - u1 - u2, u1 + 2 * u2, -u2]) / ld_norm(u1, u2)
        Sj = c @ self.S[j]; Sj1 = c @ self.S[j + 1]
        z = np.abs(np.asarray(z, float))
        return (1 - f) * np.interp(z, self.z, Sj, right=0.0) + f * np.interp(z, self.z, Sj1, right=0.0)


def agol_simple(z, u1, u2):
    """Small-R_E limit (Agol 2003): shape = I(z)/<I>, with a sharp edge."""
    return ld_profile(z, u1, u2)


# ----------------------------------------------------------------------------------------------------------------------
def disc_overlap_fraction(z, r):
    """Fraction of a small uniform disc of radius r (centre at distance z from the centre of the unit disc) that lies
    inside the unit disc (exact circle-circle overlap)."""
    z = np.abs(np.asarray(z, float))
    out = np.zeros_like(z)
    out[z <= 1 - r] = 1.0
    m = (z > 1 - r) & (z < 1 + r)
    zz = z[m]
    k0 = np.arccos(np.clip((r * r + zz * zz - 1) / (2 * r * zz), -1, 1))
    k1 = np.arccos(np.clip((1 - r * r + zz * zz) / (2 * zz), -1, 1))
    area = r * r * k0 + k1 - 0.5 * np.sqrt(np.clip((-zz + r + 1) * (zz + r - 1) * (zz - r + 1) * (zz + r + 1), 0, None))
    out[m] = area / (np.pi * r * r)
    return out


# ----------------------------------------------------------------------------------------------------------------------
def conj_geometry(P, aR, b, h, k):
    """Chord geometry at the two conjunctions for e cos w = h, e sin w = k (omega of the visible star).
    Returns tau_p, b_p (pulse: lens in front), tau_o, b_o (occultation), dt_oc = t_occ - t_pulse (no light-travel term).
    tau = time to move one stellar radius on the sky."""
    e2 = h * h + k * k
    e = np.sqrt(e2)
    se = np.sqrt(1 - e2)
    tau_p = P / (2 * np.pi * aR) * se / (1 + k)
    tau_o = P / (2 * np.pi * aR) * se / (1 - k)
    b_o = b * (1 + k) / (1 - k)
    if e < 1e-12:
        return tau_p, b, tau_o, b_o, 0.5 * P
    w = np.arctan2(k, h)

    def mean_anom(f):
        E = 2 * np.arctan2(np.sqrt(1 - e) * np.sin(f / 2), np.sqrt(1 + e) * np.cos(f / 2))
        return E - e * np.sin(E)

    dM = (mean_anom(1.5 * np.pi - w) - mean_anom(0.5 * np.pi - w)) % (2 * np.pi)
    return tau_p, b, tau_o, b_o, P * dM / (2 * np.pi)


def ltt_delay_days(a_au, m1, m2):
    """Light-travel-time delay of the observed occultation relative to the observed pulse: 2 a (M1 - M2)/((M1 + M2) c)."""
    return 2 * a_au * (m1 - m2) / (m1 + m2) * 499.004784 / 86400.0


def subsample_offsets(exp_d, max_dt=1.5 / 1440):
    n = max(1, int(np.ceil(exp_d / max_dt)))
    if n % 2 == 0:
        n += 1
    return (np.arange(n) + 0.5) / n * exp_d - 0.5 * exp_d


def pulse_model(t, tc, tau, b, K, u1, u2, table, exp_d=0.0):
    """Fractional flux change of the lensing pulse at times t (exposure-averaged)."""
    off = subsample_offsets(exp_d) if exp_d > 0 else np.zeros(1)
    x = (np.asarray(t, float)[:, None] + off[None, :] - tc) / tau
    z = np.sqrt(x * x + b * b)
    return K * table.shape(z.ravel(), K, u1, u2).reshape(z.shape).mean(axis=1)


def occ_model(t, tc, tau, b, depth, rwd, exp_d=0.0):
    """Fractional flux change (negative) during the occultation of the white dwarf."""
    off = subsample_offsets(exp_d) if exp_d > 0 else np.zeros(1)
    x = (np.asarray(t, float)[:, None] + off[None, :] - tc) / tau
    z = np.sqrt(x * x + b * b)
    return -depth * disc_overlap_fraction(z.ravel(), rwd).reshape(z.shape).mean(axis=1)


def t14_hours(tau, b, r=0.0):
    """Chord duration between the outer contacts of a disc of radius r (hours); r = 0: centre on the limb."""
    return 2 * tau * np.sqrt(np.clip((1 + r) ** 2 - b * b, 0, None)) * 24.0


def ingress_hours(tau, b, r):
    """Duration of the limb crossing of a disc of radius r (hours)."""
    return tau * (np.sqrt(np.clip((1 + r) ** 2 - b * b, 0, None)) - np.sqrt(np.clip((1 - r) ** 2 - b * b, 0, None))) * 24.0
