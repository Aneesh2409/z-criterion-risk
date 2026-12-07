"""
Phase 2 emulator and priors: the pilot's five inputs plus U6 (power-balance current density).

Same construction as the pilot emulator (risk_mc.ZEmulator), with one more table axis:
  Z = N_ava(n_Ne, n_D, f_PB, f_j) * (a_wall/a_wall0)^2
      + ln( sT(n_Ne, n_D, f_PB, f_j) * n_T/n_T0  +  sC(n_Ne, n_D, f_PB, f_j) * r0/r )
tau_CQ(n_Ne, n_D, f_PB) * (a_wall/a_wall0)^2  is also available (for step 5).
Densities passed in are ACTUAL (post-assimilation) log10 densities.
"""

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import norm

NOMINAL_P2 = dict(r=1e3, fj=1.0, aw=2.833, nt=5e19, aD=1.0, aNe=1.0, fpb=1.0)
INPUT_ORDER_P2 = ["r", "fj", "aw", "nt", "aD", "aNe", "fpb"]
GROUPS_P2 = {"U1 flux reduction": ["r"], "U2 current peaking": ["fj"], "U3 wall radius": ["aw"],
             "U4 tritium density": ["nt"], "U5 assimilation": ["aD", "aNe"], "U6 power-balance j": ["fpb"]}
FPB_PRIOR = (0.7, 1.4)   # U6 prior, uniform


def from_unit_p2(u, sigma_assim=0.35, fpb_range=FPB_PRIOR):
    """Map an (N, 7) array of uniforms to the seven inputs (dict of arrays)."""
    return dict(
        r=10.0 ** (3.0 + u[:, 0]),                     # U1 log-uniform [1e3, 1e4]
        fj=1.0 + 0.4 * u[:, 1],                        # U2 uniform [1.0, 1.4]
        aw=2.65 + 0.35 * u[:, 2],                      # U3 uniform [2.65, 3.00] m
        nt=3e19 + 4e19 * u[:, 3],                      # U4 uniform [3e19, 7e19]
        aD=np.exp(sigma_assim * norm.ppf(u[:, 4])),    # U5 lognormal, median 1
        aNe=np.exp(sigma_assim * norm.ppf(u[:, 5])),
        fpb=fpb_range[0] + (fpb_range[1] - fpb_range[0]) * u[:, 6],   # U6 uniform, nominal [0.7, 1.4]
    )


def sample_p2(rng, n, fixed=(), sigma_assim=0.35, fpb_range=FPB_PRIOR):
    u = np.clip(rng.random((n, len(INPUT_ORDER_P2))), 1e-12, 1 - 1e-12)
    x = from_unit_p2(u, sigma_assim, fpb_range)
    for k in fixed:
        x[k] = np.full(n, NOMINAL_P2[k])
    return x


class ZEmulatorU6:
    def __init__(self, path):
        t = np.load(path)
        self.log_nd, self.log_nne, self.fpb, self.fj = t["log_nd"], t["log_nne"], t["fpb"], t["fj"]
        self.aw0, self.nt0, self.r0 = float(t["a_wall_nom"]), float(t["n_t_nom"]), float(t["flux_red_nom"])
        kw = dict(bounds_error=False, fill_value=None)
        ax4 = (self.log_nne, self.log_nd, self.fpb, self.fj)
        ax3 = (self.log_nne, self.log_nd, self.fpb)
        self._nava = RegularGridInterpolator(ax4, t["Nava"], **kw)
        self._st = RegularGridInterpolator(ax4, t["sT"], **kw)
        self._lsc = RegularGridInterpolator(ax4, np.log(np.maximum(t["sC"], 1e-300)), **kw)
        self._lte = RegularGridInterpolator(ax3, np.log10(t["Te"]), **kw)
        self._ltau = RegularGridInterpolator(ax3, np.log(t["tauCQ"]), **kw)
        self.n_fail = int(np.isnan(t["Te"]).sum())

    def _clip(self, v, axis):
        return np.clip(v, axis[0], axis[-1]).ravel()

    def z(self, log_nd, log_nne, fpb, fj, aw, nt, r):
        log_nd, log_nne, fpb, fj, aw, nt, r = np.broadcast_arrays(log_nd, log_nne, fpb, fj, aw, nt, r)
        pts = np.stack([self._clip(log_nne, self.log_nne), self._clip(log_nd, self.log_nd),
                        self._clip(fpb, self.fpb), self._clip(fj, self.fj)], axis=-1)
        shp = log_nd.shape
        nava = self._nava(pts).reshape(shp) * (aw / self.aw0) ** 2
        seed = (np.maximum(self._st(pts).reshape(shp), 0.0) * (nt / self.nt0)
                + np.exp(self._lsc(pts).reshape(shp)) * (self.r0 / r))
        return nava + np.log(np.maximum(seed, 1e-300))

    def te_at(self, log_nd, log_nne, fpb=1.0):
        log_nd, log_nne, fpb = np.broadcast_arrays(log_nd, log_nne, fpb)
        pts = np.stack([self._clip(log_nne, self.log_nne), self._clip(log_nd, self.log_nd),
                        self._clip(fpb, self.fpb)], axis=-1)
        return 10 ** self._lte(pts).reshape(log_nd.shape)

    def tau_at(self, log_nd, log_nne, fpb=1.0, aw=None):
        log_nd, log_nne, fpb = np.broadcast_arrays(log_nd, log_nne, fpb)
        pts = np.stack([self._clip(log_nne, self.log_nne), self._clip(log_nd, self.log_nd),
                        self._clip(fpb, self.fpb)], axis=-1)
        tau = np.exp(self._ltau(pts).reshape(log_nd.shape))
        return tau if aw is None else tau * (np.asarray(aw) / self.aw0) ** 2

    def nominal(self, lnd, lne, **over):
        n = dict(NOMINAL_P2, **over)
        return self.z(lnd[None, :], lne[:, None], n["fpb"], n["fj"], n["aw"], n["nt"], n["r"])


def grouped_sobol_p2(f, n, rng, groups=GROUPS_P2, order=INPUT_ORDER_P2, n_boot=200):
    """Saltelli (2010) S1 and Jansen ST, grouped. f maps an (N, len(order)) unit-cube array to outputs."""
    a = np.clip(rng.random((n, len(order))), 1e-12, 1 - 1e-12)
    b = np.clip(rng.random((n, len(order))), 1e-12, 1 - 1e-12)
    fa, fb = f(a), f(b)
    var = np.var(np.concatenate([fa, fb]))
    out = {}
    for g, keys in groups.items():
        ab = a.copy()
        cols = [order.index(k) for k in keys]
        ab[:, cols] = b[:, cols]
        fab = f(ab)
        s1 = np.mean(fb * (fab - fa)) / var if var > 0 else np.nan
        st_terms = 0.5 * (fa - fab) ** 2
        st = np.mean(st_terms) / var if var > 0 else np.nan
        boot = [np.mean(st_terms[idx]) / var for idx in (rng.integers(0, n, n) for _ in range(n_boot))] if var > 0 else [np.nan]
        out[g] = (s1, st, np.percentile(boot, 2.5), np.percentile(boot, 97.5))
    return out, var
