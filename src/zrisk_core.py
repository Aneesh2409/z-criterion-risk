"""
Shared physics set-up for the probabilistic Z-criterion pilot.

Wraps the authors' Zcriterion package (Zaar, Pusztai, Ekmark & Fulop 2026,
arXiv:2603.20485) for the ITER DT case of their Fig. 3a.

Two-step structure (this is what keeps the Monte Carlo cheap):
  1. plasma_state(n_D, n_Ne)  -> equilibrium temperature + charge states.
     Slow (~0.1-0.2 s per point) because it solves Ohmic heating = radiation.
     It depends only on the densities and the AVERAGE current density, so it
     is computed once per grid point.
  2. z_value(state, ...)      -> Z = N_ava + ln(n_seed) for given uncertain
     inputs (photon flux, current peaking, wall radius, tritium density).
     Fast, and re-evaluated many times on top of a stored state.
"""

import warnings

import numpy as np

from Zcriterion import atomicPhysics as ap
from Zcriterion import plasma, runaway
from Zcriterion.ADAS.rates import get_rate

# ---- Fixed ITER DT set-up (Zaar et al. 2026, Fig. 3a) ----
IP0 = 15e6                      # pre-disruption plasma current [A]
R0 = 6.2                        # major radius [m]
A_MINOR = 2.0                   # minor radius [m] (gives j0 = 1.19 MA/m^2, as in the paper)
A_WALL = 2.833                  # nominal effective wall radius [m]
J0_AVG = IP0 / (np.pi * A_MINOR**2)                            # average current density [A/m^2]
L_SELF = plasma.mu0 * R0 * plasma.calc_selfInductance(R0, A_MINOR)  # mu0 R (ln(8R/a) - 2) [H]
N_D_BG = 5e19                   # background deuterium before injection [m^-3]
N_T_NOM = 5e19                  # nominal tritium density [m^-3]
GAMMA_FLUX_FULL = 1.0e18        # ITER DT photon flux during burn [m^-2 s^-1] (Table 1)
FLUX_REDUCTION_NOM = 1e3        # nominal reduction after the TQ (Sec. 4.2)
C_COMPTON = np.array([1.2, 0.8, 0.0])  # ITER DT Compton-spectrum fit (Table 1)

# Charge-number array matching the charge-state layout: hydrogenic (Z=1, states 0..1), then Ne (Z=10, states 0..10)
Z_ARR = np.concatenate([np.full(2, 1.0), np.full(11, 10.0)])

_RATES = None


def load_rates():
    """Load the OPEN-ADAS rate interpolators once per process."""
    global _RATES
    if _RATES is None:
        species = ["D", "Ne"]  # D uses the same ADAS hydrogen files as H in the package
        _RATES = dict(
            ion=[get_rate(s, "scd") for s in species],
            rec=[get_rate(s, "acd") for s in species],
            plt=[get_rate(s, "plt") for s in species],
            prb=[get_rate(s, "prb") for s in species],
        )
    return _RATES


def plasma_state(n_d_inj, n_ne, t_guess=10.0, j_pb=None):
    """
    Equilibrium post-disruption state for injected D and Ne densities [m^-3].

    The hydrogenic density used for atomic physics is the injected D plus the
    background D and T (T has the same atomic rates as D). Temperature is set by
    Ohmic heating at the AVERAGE current density balancing line radiation and
    bremsstrahlung (Zaar et al. Eqs. 3.14-3.15).

    j_pb: current density used in the power balance (Ohmic heating). Default is the
    average j0, as in the paper. Phase 2 input U6 varies it (paper Sec. 5.1).

    Returns dict(Te, n_j, Z0) or None if the temperature solve fails.
    """
    r = load_rates()
    if j_pb is None:
        j_pb = J0_AVG
    n_h = n_d_inj + N_D_BG + N_T_NOM
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            te = ap.equilibriumTemperature(
                [np.array([n_h]), np.array([n_ne])], j_pb, np.array([t_guess]),
                r["ion"], r["rec"], r["plt"], r["prb"])[0]
            if not np.isfinite(te):
                return None
            n_j, z0 = ap.coronalEquilibrium([np.array(n_h), np.array(n_ne)], te, r["ion"], r["rec"])
        except Exception:
            return None
    return dict(Te=float(te), n_j=np.ravel(n_j), Z0=np.ravel(z0).astype(float))


def z_value(state, flux_reduction=FLUX_REDUCTION_NOM, f_j=1.0, a_wall=A_WALL,
            n_t=N_T_NOM, analytical=True):
    """
    Z = N_ava + ln(n_seed_tritium + n_seed_Compton) for one plasma state.

    f_j scales the current density used for the runaway dynamics (avalanche and
    seeds) relative to the average; atomic physics stays at the average
    (Zaar et al. Sec. 5.1). Returns (Z, N_ava, seed_T, seed_C).
    """
    te, n_j, z0 = state["Te"], state["n_j"], state["Z0"]
    j_re = J0_AVG * f_j
    flux = GAMMA_FLUX_FULL / flux_reduction
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        n_ava = runaway.calc_N_ava(Z_ARR, z0, n_j, te, j_re, R0, a_wall, L_SELF,
                                   analytical=analytical)
        s_t = runaway.calc_tritiumSeed(Z_ARR, z0, n_j, te, n_t, j_re, R0, A_MINOR, L_SELF,
                                       analytical=analytical)
        s_c = runaway.calc_comptonSeed(Z_ARR, z0, n_j, te, j_re, R0, A_MINOR, L_SELF, flux,
                                       C=C_COMPTON, analytical=analytical)
    n_ava = float(np.ravel(n_ava)[0])
    s_t = float(np.ravel(s_t)[0])
    s_c = float(np.ravel(s_c)[0])
    seed = s_t + s_c
    z = n_ava + np.log(seed) if seed > 0 else -np.inf
    return z, n_ava, s_t, s_c


def terms_over_fj(state, fj, analytical=True):
    """
    N_ava, tritium seed and Compton seed for an ARRAY of current-peaking
    factors, at nominal flux, wall radius and tritium density.

    Same calls as z_value, but the package accepts an array of current
    densities, so all f_j levels go through in one call each. The results are
    identical to looping z_value over fj (checked), and about 7x faster.
    Returns three arrays shaped like fj.
    """
    te, n_j, z0 = state["Te"], state["n_j"], state["Z0"]
    j_re = J0_AVG * np.asarray(fj, float)
    flux = GAMMA_FLUX_FULL / FLUX_REDUCTION_NOM
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        n_ava = runaway.calc_N_ava(Z_ARR, z0, n_j, te, j_re, R0, A_WALL, L_SELF,
                                   analytical=analytical)
        s_t = runaway.calc_tritiumSeed(Z_ARR, z0, n_j, te, N_T_NOM, j_re, R0, A_MINOR, L_SELF,
                                       analytical=analytical)
        s_c = runaway.calc_comptonSeed(Z_ARR, z0, n_j, te, j_re, R0, A_MINOR, L_SELF, flux,
                                       C=C_COMPTON, analytical=analytical)
    shape = np.shape(fj)
    return (np.broadcast_to(np.ravel(n_ava), shape).astype(float),
            np.broadcast_to(np.ravel(s_t), shape).astype(float),
            np.broadcast_to(np.ravel(s_c), shape).astype(float))


def tau_cq(state, a_wall=A_WALL):
    """Current-quench time [s] from the package (Zaar et al. Eq. 2.21), same inputs as N_ava uses."""
    n_j, z0 = state["n_j"], state["Z0"]
    n_e_free = float(np.sum(z0 * n_j))
    z_eff = float(np.sum(z0 ** 2 * n_j) / n_e_free)
    return float(np.ravel(plasma.calc_tau_CQ(state["Te"], n_e_free, z_eff, R0, a_wall, L_SELF))[0])


def stable_roots(n_d_inj, n_ne, j_pb=None, n_scan=400):
    """
    ALL stable solutions of Ohmic heating = radiation (Phase 2, step P2.4).

    Scans log10(P_ohm / P_rad) on a log temperature grid (0.2 eV - 10 keV, the package's
    own search interval) and refines every crossing with brentq. A solution is STABLE when
    heating exceeds radiation just below it and radiation exceeds heating just above it
    (sign + -> -): a small temperature perturbation is pushed back. The package's
    equilibriumTemperature returns the coldest stable solution; this returns all of them,
    coldest first, so the hottest can be used for the branch-choice bracket.
    """
    from scipy.optimize import brentq
    r = load_rates()
    if j_pb is None:
        j_pb = J0_AVG
    n_h = n_d_inj + N_D_BG + N_T_NOM
    nz = [np.array(n_h), np.array(n_ne)]
    t_grid = np.geomspace(0.2, 1e4, n_scan)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")

        def f(t):
            return ap.powerBalance(nz, t, j_pb, r["ion"], r["rec"], r["plt"], r["prb"], solveInLogScale=True)

        vals = np.ravel(f(t_grid))
        roots = []
        for i in range(len(t_grid) - 1):
            a, b = vals[i], vals[i + 1]
            if np.isfinite(a) and np.isfinite(b) and a > 0 > b:
                try:
                    lo, hi = np.log10(t_grid[i]), np.log10(t_grid[i + 1])
                    roots.append(10 ** brentq(lambda lt: float(np.ravel(f(np.array([10 ** lt])))[0]), lo, hi,
                                              rtol=1e-6))
                except Exception:
                    pass
    return roots


def state_at_temperature(n_d_inj, n_ne, te):
    """Charge states at a GIVEN temperature (same construction as plasma_state)."""
    r = load_rates()
    n_h = n_d_inj + N_D_BG + N_T_NOM
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        n_j, z0 = ap.coronalEquilibrium([np.array(n_h), np.array(n_ne)], te, r["ion"], r["rec"])
    return dict(Te=float(te), n_j=np.ravel(n_j), Z0=np.ravel(z0).astype(float))
