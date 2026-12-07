"""
Pilot step 2: probabilistic Z criterion.

Uses the table from build_tables.py (the authors' Zcriterion outputs) plus the
exact scalings of the criterion:
    Z = N_ava(f_j) * (a_wall / 2.833)^2
        + ln( seed_T(f_j) * n_T / 5e19  +  seed_C(f_j) * 1e3 / flux_reduction )
evaluated at the ACTUAL densities  n = target * alpha  (assimilation error).

Steps:
  1. emulator check      table + scalings vs direct Zcriterion calls
  2. C0                  priors collapsed to nominal -> must reproduce the Z = 0 step exactly
  3. risk map            P(Z > 0) over (n_D, n_Ne), all priors
  4. margins             nominal Z = 0 line vs the P = 5% contour, per n_D column
  5. controls            C1 (U2 fixed), C2 (U3-U5 fixed), leave-one-out for every input
  6. attribution         grouped Sobol indices (S1, total effect ST) at 5 boundary points
  7. convexity           nominal Z vs E[Z], median Z and P(Z > 0) at those points
  8. summary            margin fraction and attribution, in brief

Run from the project root (after build_tables.py):
  python src/risk_mc.py
  python src/risk_mc.py --samples 2000 --sobol-n 8192   # quicker
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))

RESULTS = Path("results")
FIGURES = Path("figures")
TABLE_FILE = RESULTS / "tables.npz"
SUMMARY_FILE = RESULTS / "risk_summary.txt"

DOMAIN_ND = (20.0, 22.0)    # plotted domain, log10 m^-3 (paper's Fig. 3a)
DOMAIN_NNE = (16.0, 20.0)
LOG2 = np.log10(2.0)
Z_CLIP = (-40.0, 60.0)      # Z clipped to this range for Sobol / E[Z] (only the sign matters for risk)

# ---- Priors (README, table of uncertain inputs) ----
NOMINAL = dict(r=1e3, fj=1.0, aw=2.833, nt=5e19, aD=1.0, aNe=1.0)
GROUPS = {"U1 flux reduction": ["r"], "U2 current peaking": ["fj"], "U3 wall radius": ["aw"],
          "U4 tritium density": ["nt"], "U5 assimilation": ["aD", "aNe"]}
INPUT_ORDER = ["r", "fj", "aw", "nt", "aD", "aNe"]
SIGMA_LN_ASSIM = 0.35
OUT_SUFFIX = ""


def from_unit(u):
    """Map a (N, 6) array of uniforms to the six inputs (dict of arrays)."""
    return dict(
        r=10.0 ** (3.0 + u[:, 0]),                       # U1 log-uniform [1e3, 1e4]
        fj=1.0 + 0.4 * u[:, 1],                          # U2 uniform [1.0, 1.4]
        aw=2.65 + 0.35 * u[:, 2],                        # U3 uniform [2.65, 3.00] m
        nt=3e19 + 4e19 * u[:, 3],                        # U4 uniform [3e19, 7e19]
        aD=np.exp(SIGMA_LN_ASSIM * norm.ppf(u[:, 4])),   # U5 lognormal, median 1
        aNe=np.exp(SIGMA_LN_ASSIM * norm.ppf(u[:, 5])),
    )


def sample_inputs(rng, n, fixed=()):
    """Draw n input sets; any input named in `fixed` is held at its nominal value."""
    u = np.clip(rng.random((n, len(INPUT_ORDER))), 1e-12, 1 - 1e-12)
    x = from_unit(u)
    for k in fixed:
        x[k] = np.full(n, NOMINAL[k])
    return x


class ZEmulator:
    """Z from the stored table plus the exact flux / a_wall / n_T scalings."""

    def __init__(self, path):
        t = np.load(path)
        self.log_nd, self.log_nne, self.fj = t["log_nd"], t["log_nne"], t["fj"]
        self.aw0, self.nt0, self.r0 = float(t["a_wall_nom"]), float(t["n_t_nom"]), float(t["flux_red_nom"])
        axes = (self.log_nne, self.log_nd, self.fj)
        kw = dict(bounds_error=False, fill_value=None)
        self._nava = RegularGridInterpolator(axes, t["Nava"], **kw)
        self._st = RegularGridInterpolator(axes, t["sT"], **kw)
        self._lsc = RegularGridInterpolator(axes, np.log(np.maximum(t["sC"], 1e-300)), **kw)
        self.te = t["Te"]
        self._lte = RegularGridInterpolator((self.log_nne, self.log_nd), np.log10(t["Te"]), **kw)

    def te_at(self, log_nd, log_nne):
        """Equilibrium temperature [eV] at ACTUAL log10 densities (depends on densities only)."""
        log_nd, log_nne = np.broadcast_arrays(log_nd, log_nne)
        pts = np.stack([np.clip(log_nne, self.log_nne[0], self.log_nne[-1]).ravel(),
                        np.clip(log_nd, self.log_nd[0], self.log_nd[-1]).ravel()], axis=-1)
        return 10 ** self._lte(pts).reshape(log_nd.shape)

    def z(self, log_nd, log_nne, fj, aw, nt, r):
        """All arguments broadcastable; densities are ACTUAL log10 densities."""
        log_nd, log_nne, fj, aw, nt, r = np.broadcast_arrays(log_nd, log_nne, fj, aw, nt, r)
        pts = np.stack([np.clip(log_nne, self.log_nne[0], self.log_nne[-1]).ravel(),
                        np.clip(log_nd, self.log_nd[0], self.log_nd[-1]).ravel(),
                        np.clip(fj, self.fj[0], self.fj[-1]).ravel()], axis=-1)
        nava = self._nava(pts).reshape(log_nd.shape) * (aw / self.aw0) ** 2
        seed = (np.maximum(self._st(pts).reshape(log_nd.shape), 0.0) * (nt / self.nt0)
                + np.exp(self._lsc(pts).reshape(log_nd.shape)) * (self.r0 / r))
        return nava + np.log(np.maximum(seed, 1e-300))


def eval_axes(emu):
    nd_mask = (emu.log_nd >= DOMAIN_ND[0] - 1e-9) & (emu.log_nd <= DOMAIN_ND[1] + 1e-9)
    ne_mask = (emu.log_nne >= DOMAIN_NNE[0] - 1e-9) & (emu.log_nne <= DOMAIN_NNE[1] + 1e-9)
    return emu.log_nd[nd_mask], emu.log_nne[ne_mask]


def nominal_map(emu, lnd, lne):
    n = NOMINAL
    return emu.z(lnd[None, :], lne[:, None], n["fj"], n["aw"], n["nt"], n["r"])


def risk_map(emu, lnd, lne, x, chunk=200):
    """P(Z > 0) on the grid for the input samples x (common across all grid points)."""
    n = len(x["r"])
    count = np.zeros((len(lne), len(lnd)))
    for s in range(0, n, chunk):
        sl = slice(s, min(s + chunk, n))
        z = emu.z(lnd[None, :, None] + np.log10(x["aD"][sl])[None, None, :],
                  lne[:, None, None] + np.log10(x["aNe"][sl])[None, None, :],
                  x["fj"][sl][None, None, :], x["aw"][sl][None, None, :],
                  x["nt"][sl][None, None, :], x["r"][sl][None, None, :])
        count += (z > 0).sum(axis=-1)
    return count / n


def two_sided_maps(emu, lnd, lne, x, te_hot=50.0, chunk=200):
    """EXPLORATORY. P(T_e > te_hot) (plasma not collapsed) and P(Z <= 0 and T_e <= te_hot) per design."""
    n = len(x["r"])
    hot = np.zeros((len(lne), len(lnd)))
    ok = np.zeros((len(lne), len(lnd)))
    for s in range(0, n, chunk):
        sl = slice(s, min(s + chunk, n))
        a = lnd[None, :, None] + np.log10(x["aD"][sl])[None, None, :]
        b = lne[:, None, None] + np.log10(x["aNe"][sl])[None, None, :]
        te = emu.te_at(a, b)
        z = emu.z(a, b, x["fj"][sl][None, None, :], x["aw"][sl][None, None, :],
                  x["nt"][sl][None, None, :], x["r"][sl][None, None, :])
        hot += (te > te_hot).sum(axis=-1)
        ok += ((z <= 0) & (te <= te_hot)).sum(axis=-1)
    return hot / n, ok / n


def lowest_crossing(field, lne, thr):
    """
    Per n_D column: log10 n_Ne where `field` first reaches `thr` going up in n_Ne.
    Returns (value, code): code 0 = interior crossing, -1 = already >= thr at the
    bottom of the domain, +1 = never reaches thr in the domain.
    """
    vals, codes = [], []
    for j in range(field.shape[1]):
        col = field[:, j]
        if col[0] >= thr:
            vals.append(lne[0]); codes.append(-1); continue
        idx = np.flatnonzero(col >= thr)
        if idx.size == 0:
            vals.append(lne[-1]); codes.append(+1); continue
        i = idx[0]
        a, b = col[i - 1], col[i]
        f = (thr - a) / (b - a) if b != a else 0.0
        vals.append(lne[i - 1] + f * (lne[i] - lne[i - 1])); codes.append(0)
    return np.array(vals), np.array(codes)


def margins(z_nom, p_map, lne, lnd):
    """
    Operationalisation: the boundary is the
    nominal Z = 0 line; its 'horizontal part' is every n_D column where that line crosses
    inside the domain. The margin there is log10(n_Ne at Z_nom = 0) - log10(n_Ne at P = 5%).
    If the P = 5% contour leaves the domain, the margin is at least the distance to the edge.
    The vertical recombination wall is reported separately as a shift in n_D.
    """
    nom, nom_code = lowest_crossing(z_nom, lne, 0.0)
    p5, p5_code = lowest_crossing(p_map, lne, 0.05)
    horiz = nom_code == 0
    m = nom - p5    # > 0: the 95%-safe region is BELOW the nominal line (nominal is optimistic)
    frac = float(np.mean(np.abs(m[horiz]) >= LOG2 - 1e-12)) if horiz.any() else np.nan

    def wall(field, thr):
        hit = np.flatnonzero(field[0, :] >= thr)   # bottom row: unsafe even at the lowest neon
        return lnd[hit[0]] if hit.size else np.nan

    return dict(nom=nom, nom_code=nom_code, p5=p5, p5_code=p5_code, margin=m, horiz=horiz,
                frac_ge2=frac, max_abs=float(np.nanmax(np.abs(m[horiz]))) if horiz.any() else np.nan,
                wall_nom=wall(z_nom, 0.0), wall_p5=wall(p_map, 0.05))


def grouped_sobol(f, n, rng, n_boot=200):
    """
    Grouped Sobol indices with Saltelli (2010) S1 and Jansen ST estimators.
    f maps a (N, 6) unit-cube array to outputs. Returns dict group -> (S1, ST, ST_lo, ST_hi).
    """
    a = np.clip(rng.random((n, len(INPUT_ORDER))), 1e-12, 1 - 1e-12)
    b = np.clip(rng.random((n, len(INPUT_ORDER))), 1e-12, 1 - 1e-12)
    fa, fb = f(a), f(b)
    var = np.var(np.concatenate([fa, fb]))
    out = {}
    for g, keys in GROUPS.items():
        ab = a.copy()
        cols = [INPUT_ORDER.index(k) for k in keys]
        ab[:, cols] = b[:, cols]
        fab = f(ab)
        s1 = np.mean(fb * (fab - fa)) / var
        st_terms = 0.5 * (fa - fab) ** 2
        st = np.mean(st_terms) / var
        boot = [np.mean(st_terms[idx]) / var for idx in (rng.integers(0, n, n) for _ in range(n_boot))]
        out[g] = (s1, st, np.percentile(boot, 2.5), np.percentile(boot, 97.5))
    return out, var


def direct_check(emu, rng, points, k=40):
    """
    Compare emulator Z with direct Zcriterion calls at random inputs near the boundary.
    Near the boundary Z jumps between ~-23 (hot branch, T_e of hundreds of eV) and ~+10
    (collapsed plasma), so large |dZ| there means the cliff was located slightly off;
    sign agreement is what matters for P(Z > 0).
    """
    import zrisk_core as zc
    zc.load_rates()
    errs, agree = [], 0
    for _ in range(k):
        lnd0, lne0 = points[rng.integers(len(points))]
        x = sample_inputs(rng, 1)
        lnd, lne = lnd0 + np.log10(x["aD"][0]), lne0 + np.log10(x["aNe"][0])
        state = zc.plasma_state(10 ** lnd, 10 ** lne)
        if state is None:
            continue
        z_dir = zc.z_value(state, flux_reduction=x["r"][0], f_j=x["fj"][0], a_wall=x["aw"][0],
                           n_t=x["nt"][0], analytical=True)[0]
        z_emu = float(emu.z(lnd, lne, x["fj"][0], x["aw"][0], x["nt"][0], x["r"][0]))
        errs.append(abs(z_dir - z_emu))
        agree += (z_dir > 0) == (z_emu > 0)
    return np.array(errs), agree, len(errs)


def make_figures(lnd, lne, z_nom, p_all, scen_maps, sobol_res, design):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    X, Y = np.meshgrid(10 ** lnd, 10 ** lne)
    zn = np.where(np.isfinite(z_nom), z_nom, -40)

    fig, ax = plt.subplots(figsize=(6, 4.8))
    pc = ax.pcolormesh(X, Y, p_all, cmap="magma", shading="auto", vmin=0, vmax=1)
    fig.colorbar(pc, ax=ax, label="P(Z > 0)  [probability of significant RE generation]")
    ax.contour(X, Y, zn, levels=[0], colors="cyan", linewidths=2)
    ax.contour(X, Y, p_all, levels=[0.05], colors="white", linestyles="--", linewidths=1.8)
    ax.contour(X, Y, p_all, levels=[0.5], colors="white", linewidths=1.2)
    for d in design:
        ax.plot(10 ** d[0], 10 ** d[1], "o", ms=6, mfc="none", mec="lime", mew=1.5)
    ax.legend(handles=[Line2D([], [], color="cyan", lw=2, label="nominal Z = 0 (Zaar et al.)"),
                       Line2D([], [], color="white", lw=1.8, ls="--", label="P = 5% (95% safe below)"),
                       Line2D([], [], color="white", lw=1.2, label="P = 50%"),
                       Line2D([], [], color="lime", marker="o", ls="", mfc="none", label="Sobol design points")],
              loc="upper left", fontsize=7, facecolor="0.3", labelcolor="white")
    ax.set(xscale="log", yscale="log", xlabel="target n_D [m^-3]", ylabel="target n_Ne [m^-3]",
           title="Probabilistic Z criterion, ITER DT (all priors)")
    fig.tight_layout()
    fig.savefig(FIGURES / "risk_map.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.8))
    ax.contour(X, Y, zn, levels=[0], colors="k", linewidths=2.5)
    handles = [Line2D([], [], color="k", lw=2.5, label="nominal Z = 0")]
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for (name, pm), col in zip(scen_maps.items(), colors):
        ax.contour(X, Y, pm, levels=[0.05], colors=[col], linewidths=1.4)
        handles.append(Line2D([], [], color=col, lw=1.4, label=f"P=5%: {name}"))
    ax.legend(handles=handles, fontsize=6.5, loc="upper left")
    ax.set(xscale="log", yscale="log", xlabel="target n_D [m^-3]", ylabel="target n_Ne [m^-3]",
           title="95%-safe boundary under each control")
    fig.tight_layout()
    fig.savefig(FIGURES / "risk_controls.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(sobol_res), figsize=(2.6 * len(sobol_res), 3.4), sharey=True)
    names = list(GROUPS)
    for ax, (label, res) in zip(np.atleast_1d(axes), sobol_res.items()):
        st = [res[g][1] for g in names]
        s1 = [res[g][0] for g in names]
        err = [[res[g][1] - res[g][2] for g in names], [res[g][3] - res[g][1] for g in names]]
        xs = np.arange(len(names))
        ax.bar(xs - 0.2, s1, 0.4, label="S1 (first order)", color="0.6")
        ax.bar(xs + 0.2, st, 0.4, yerr=err, label="ST (total effect)", color="tab:red", capsize=2)
        ax.set_xticks(xs, [g.split()[0] for g in names])
        ax.set_title(label, fontsize=8)
        ax.axhline(0.2, color="k", lw=0.6, ls=":")
        ax.set_ylim(0, 1.05)
    np.atleast_1d(axes)[0].set_ylabel("Sobol index of Z")
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "sobol.png", dpi=150)
    plt.close(fig)


def make_two_sided_figure(lnd, lne, z_nom, p_all, p_hot, p_ok):
    """EXPLORATORY figure: RE risk vs no-collapse risk."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    X, Y = np.meshgrid(10 ** lnd, 10 ** lne)
    fig, ax = plt.subplots(figsize=(6, 4.8))
    pc = ax.pcolormesh(X, Y, p_ok, cmap="viridis", shading="auto", vmin=0, vmax=1)
    fig.colorbar(pc, ax=ax, label="P(Z <= 0 and T_e <= 50 eV)  [EXPLORATORY]")
    ax.contour(X, Y, np.where(np.isfinite(z_nom), z_nom, -40), levels=[0], colors="cyan", linewidths=2)
    ax.contour(X, Y, p_all, levels=[0.05], colors="white", linestyles="--", linewidths=1.5)
    ax.contour(X, Y, p_hot, levels=[0.05], colors="orange", linestyles="--", linewidths=1.5)
    ax.legend(handles=[Line2D([], [], color="cyan", lw=2, label="nominal Z = 0"),
                       Line2D([], [], color="white", ls="--", label="P(Z>0) = 5%"),
                       Line2D([], [], color="orange", ls="--", label="P(T_e > 50 eV) = 5%")],
              loc="upper left", fontsize=7, facecolor="0.3", labelcolor="white")
    ax.set(xscale="log", yscale="log", xlabel="target n_D [m^-3]", ylabel="target n_Ne [m^-3]",
           title="EXPLORATORY: runaway risk vs no-collapse risk")
    fig.tight_layout()
    fig.savefig(FIGURES / "risk_two_sided.png", dpi=150)
    plt.close(fig)


def main():
    global SIGMA_LN_ASSIM, FIGURES, SUMMARY_FILE, OUT_SUFFIX
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=4000, help="Monte Carlo samples per risk map")
    ap.add_argument("--sobol-n", type=int, default=16384, help="base sample size for Sobol")
    ap.add_argument("--seed", type=int, default=20261029)
    ap.add_argument("--skip-direct", action="store_true", help="skip the direct Zcriterion check")
    ap.add_argument("--direct-k", type=int, default=40, help="number of direct Zcriterion comparisons")
    ap.add_argument("--table", default=str(TABLE_FILE), help="table file from build_tables.py")
    ap.add_argument("--sigma-assim", type=float, default=SIGMA_LN_ASSIM,
                    help="sigma(ln) of the U5 assimilation prior (nominal: 0.35; other values = sensitivity runs)")
    ap.add_argument("--tag", default="", help="suffix for output files so a sensitivity run doesn't overwrite the main run")
    args = ap.parse_args()
    SIGMA_LN_ASSIM = args.sigma_assim
    if args.tag:
        OUT_SUFFIX = f"_{args.tag}"
        FIGURES = FIGURES / args.tag
        SUMMARY_FILE = RESULTS / f"risk_summary{OUT_SUFFIX}.txt"
    FIGURES.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    t0 = time.time()
    emu = ZEmulator(args.table)
    lnd, lne = eval_axes(emu)
    rng = np.random.default_rng(args.seed)
    say(f"Table: {len(emu.log_nd)} x {len(emu.log_nne)} points, spacing {emu.log_nd[1] - emu.log_nd[0]:.3f} dec; "
        f"evaluation grid {len(lnd)} n_D x {len(lne)} n_Ne; {args.samples} MC samples per map; seed {args.seed}")
    say(f"U5 assimilation prior: sigma(ln) = {SIGMA_LN_ASSIM}"
        + ("" if SIGMA_LN_ASSIM == 0.35 else "   <-- SENSITIVITY RUN, not the nominal prior"))

    z_nom = nominal_map(emu, lnd, lne)
    nom_line, nom_code = lowest_crossing(z_nom, lne, 0.0)

    # ---- 1. emulator vs direct calls ----
    say("\n[1] Emulator check against direct Zcriterion calls (random inputs near the nominal boundary)")
    bpts = [(lnd[j], nom_line[j]) for j in range(len(lnd)) if nom_code[j] == 0]
    if args.skip_direct:
        say("    skipped (--skip-direct)")
    else:
        errs, agree, k = direct_check(emu, rng, bpts, k=args.direct_k)
        say(f"    {k} points: median |dZ| = {np.median(errs):.3f}, fraction |dZ| < 1: {np.mean(errs < 1):.2f}, "
            f"max |dZ| = {errs.max():.1f}, sign agreement {agree}/{k} ({agree / k:.0%})")
        say("    Z jumps by ~30 across the thermal-collapse cliff, so the max error is set by how sharply")
        say("    the table resolves that cliff; sign agreement is the number that matters for P(Z > 0).")

    # ---- 2. C0 ----
    x0 = sample_inputs(rng, 50, fixed=INPUT_ORDER)
    p0 = risk_map(emu, lnd, lne, x0)
    mism = int(np.sum(p0 != (z_nom > 0)))
    say(f"\n[2] C0 (all priors at nominal): {mism} grid cells differ from the deterministic Z > 0 step "
        f"-> {'PASS' if mism == 0 else 'FAIL'}")

    # ---- 3-5. risk maps and controls ----
    scenarios = {"all priors": ()}
    scenarios["C1: U2 fixed"] = ("fj",)
    scenarios["C2: U3-U5 fixed"] = ("aw", "nt", "aD", "aNe")
    for g, keys in GROUPS.items():
        if g.startswith("U2"):
            continue
        scenarios[f"LOO: {g.split()[0]} fixed"] = tuple(keys)
    maps, mres = {}, {}
    say("\n[3-5] Risk maps, margins and controls")
    say("    margin = log10(n_Ne on nominal Z=0) - log10(n_Ne on P=5%);  >0 means the 95%-safe neon level is")
    say("    BELOW the nominal line (nominal optimistic); factor 2 = 0.301 dec")
    say(f"    {'scenario':<22} {'frac cols |margin|>=2x':>22} {'median margin':>14} {'max |margin|':>13} "
        f"{'wall shift (dec n_D)':>21}")
    for name, fixed in scenarios.items():
        x = sample_inputs(np.random.default_rng(args.seed + 1), args.samples, fixed=fixed)  # common random numbers
        pm = risk_map(emu, lnd, lne, x)
        maps[name] = pm
        r = margins(z_nom, pm, lne, lnd)
        mres[name] = r
        med = np.nanmedian(r["margin"][r["horiz"]]) if r["horiz"].any() else np.nan
        ws = r["wall_p5"] - r["wall_nom"]
        say(f"    {name:<22} {r['frac_ge2']:>22.2f} {med:>+14.2f} {r['max_abs']:>13.2f} {ws:>+21.2f}")
    np.savez(RESULTS / f"risk_maps{OUT_SUFFIX}.npz", log_nd=lnd, log_nne=lne, z_nominal=z_nom,
             **{k.replace(" ", "_").replace(":", ""): v for k, v in maps.items()})

    say("\n    Margin along the boundary (all priors / U2 fixed), selected n_D columns:")
    step = max(1, len(lnd) // 10)
    for j in range(0, len(lnd), step):
        if nom_code[j] != 0:
            continue
        a, c = mres["all priors"], mres["C1: U2 fixed"]
        say(f"      n_D={10 ** lnd[j]:.1e}: nominal n_Ne={10 ** nom_line[j]:.1e}  "
            f"P=5% at {10 ** a['p5'][j]:.1e}{'(edge)' if a['p5_code'][j] else ''}"
            f"  [factor {10 ** a['margin'][j]:.2f}]   U2 fixed: {10 ** c['p5'][j]:.1e}"
            f"{'(edge)' if c['p5_code'][j] else ''} [factor {10 ** c['margin'][j]:.2f}]")

    # ---- 6-7. Sobol + convexity at design points ----
    targets = [20.0, 20.5, 21.0, 21.4, 21.7]
    design = []
    for tnd in targets:
        j = int(np.argmin(abs(lnd - tnd)))
        if nom_code[j] == 0:
            design.append((lnd[j], nom_line[j]))
    say(f"\n[6] Grouped Sobol indices of Z (Z clipped to {Z_CLIP}) at {len(design)} points on the nominal boundary,"
        f" N = {args.sobol_n}")
    sobol_res = {}
    conv = []
    for (dnd, dne) in design:
        def f(u, dnd=dnd, dne=dne):
            x = from_unit(u)
            z = emu.z(dnd + np.log10(x["aD"]), dne + np.log10(x["aNe"]), x["fj"], x["aw"], x["nt"], x["r"])
            return np.clip(z, *Z_CLIP)
        res, var = grouped_sobol(f, args.sobol_n, rng)
        label = f"n_D={10 ** dnd:.1e}\nn_Ne={10 ** dne:.1e}"
        sobol_res[label] = res
        say(f"    n_D={10 ** dnd:.1e}, n_Ne={10 ** dne:.1e}  (Var Z = {var:.1f})")
        for g, (s1, st, lo, hi) in res.items():
            say(f"       {g:<20} S1 = {s1:5.2f}   ST = {st:5.2f}  [{lo:.2f}, {hi:.2f}]")
        u = np.clip(rng.random((args.sobol_n, len(INPUT_ORDER))), 1e-12, 1 - 1e-12)
        zs = f(u)
        conv.append((dnd, dne, zs.mean(), np.median(zs), (zs > 0).mean()))

    say("\n[7] Convexity check at the design points (nominal Z = 0 there by construction)")
    say(f"    {'n_D':>9} {'n_Ne':>9} {'E[Z]':>8} {'median Z':>9} {'P(Z>0)':>8}")
    for dnd, dne, ez, mz, pz in conv:
        say(f"    {10 ** dnd:>9.1e} {10 ** dne:>9.1e} {ez:>+8.2f} {mz:>+9.2f} {pz:>8.2f}")
    say("    (P(Z>0) is the chance of significant RE generation for a design placed exactly on the nominal line)")

    # ---- 8. Summary ----
    say("\n[8] Summary")
    a_all, a_c1 = mres["all priors"]["frac_ge2"], mres["C1: U2 fixed"]["frac_ge2"]
    say(f"    fraction of the boundary with margin >= 2x: all priors {a_all:.2f}, with U2 fixed {a_c1:.2f}")
    two_big = any(sum(res[g][1] >= 0.2 for g in GROUPS) >= 2 for res in sobol_res.values())
    dominant = [max(res, key=lambda g: res[g][1]) for res in sobol_res.values()]
    say(f"    >= 2 inputs with ST >= 0.2 at some point: {two_big}; largest index along the boundary: "
        f"{', '.join(d.split()[0] for d in dominant)}")

    # ---- 9. EXPLORATORY ----
    say("\n[9] EXPLORATORY")
    say("    (i) Sobol indices of the breach indicator 1[Z > 0] (risk itself, rather than Z):")
    for (dnd, dne), label in zip(design, sobol_res):
        def g(u, dnd=dnd, dne=dne):
            x = from_unit(u)
            z = emu.z(dnd + np.log10(x["aD"]), dne + np.log10(x["aNe"]), x["fj"], x["aw"], x["nt"], x["r"])
            return (z > 0).astype(float)
        res, var = grouped_sobol(g, args.sobol_n, rng)
        st = ", ".join(f"{k.split()[0]} {v[1]:.2f}" for k, v in res.items())
        say(f"       n_D={10 ** dnd:.1e}, n_Ne={10 ** dne:.1e}: ST = {st}")
    x_all = sample_inputs(np.random.default_rng(args.seed + 1), args.samples)
    p_hot, p_ok = two_sided_maps(emu, lnd, lne, x_all)
    say("    (ii) Two failure modes: P(T_e > 50 eV) = plasma not collapsed (Zaar et al.: few REs above ~50 eV,")
    say("         but thermal and EM loads are not modelled); 'doubly safe' = Z <= 0 AND T_e <= 50 eV.")
    best = np.unravel_index(np.argmax(p_ok), p_ok.shape)
    say(f"         max P(doubly safe) = {p_ok.max():.2f} at n_D={10 ** lnd[best[1]]:.1e}, n_Ne={10 ** lne[best[0]]:.1e};"
        f" area with P(doubly safe) >= 0.95: {(p_ok >= 0.95).mean():.1%} of the map")
    for tnd in [20.0, 20.5, 21.0, 21.4, 21.7]:
        j = int(np.argmin(abs(lnd - tnd)))
        say(f"         n_D={10 ** lnd[j]:.1e}: max over n_Ne of P(doubly safe) = {p_ok[:, j].max():.2f}")
    np.savez(RESULTS / f"risk_exploratory{OUT_SUFFIX}.npz", log_nd=lnd, log_nne=lne, p_hot=p_hot, p_ok=p_ok)
    make_two_sided_figure(lnd, lne, z_nom, maps["all priors"], p_hot, p_ok)

    make_figures(lnd, lne, z_nom, maps["all priors"], maps, sobol_res, design)
    say(f"\nSaved {FIGURES}/risk_map.png, risk_controls.png, sobol.png, risk_two_sided.png; "
        f"results/risk_maps{OUT_SUFFIX}.npz, risk_exploratory{OUT_SUFFIX}.npz")
    say(f"Total time {(time.time() - t0) / 60:.1f} min")
    SUMMARY_FILE.write_text("\n".join(lines), encoding="utf-8")
    print(f"Summary written to {SUMMARY_FILE}")


if __name__ == "__main__":
    main()
