"""
PHASE 2, step P2.4: branch-choice bracket (descriptive).

The power balance (Ohmic heating = radiation) can have two stable solutions, a hot one
(hundreds of eV) and a cold, collapsed one (~10-30 eV). The package always takes the
COLDEST stable solution ("the plasma crashes in the thermal quench, then Ohmic heating
re-warms it from below and it stops in the first valley"). This script recomputes the
nominal map taking the HOTTEST stable solution instead ("the plasma never fell below the
unstable middle solution") and reports:
  - where the two stable solutions coexist (the bistable band), column by column;
  - how far the Z = 0 line moves between the two choices;
  - regression checks: the coldest-solution map must reproduce the pilot table.

Nominal inputs everywhere (f_PB = 1, flux reduction 1e3, a_wall 2.833, n_T 5e19);
Z is computed at f_j = 1.0 (Fig. 3a set-up) and f_j = 1.4 (Sec. 5.1 set-up).

Run from the project root:   python src/p2_branch.py
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zrisk_core as zc  # noqa: E402
from p2_common import classify_segments  # noqa: E402
from risk_mc import DOMAIN_ND, DOMAIN_NNE, lowest_crossing  # noqa: E402

RESULTS = Path("results")
FIGURES = Path("figures")
FJ = np.array([1.0, 1.4])


def _init():
    zc.load_rates()


def _z_of_state(state):
    nava, s_t, s_c = zc.terms_over_fj(state, FJ, analytical=True)
    seed = np.maximum(s_t, 0) + s_c
    return np.where(seed > 0, nava + np.log(np.maximum(seed, 1e-300)), -np.inf)


def _row(args):
    i, n_ne, n_d_vals = args
    m = len(n_d_vals)
    nroot = np.zeros(m, int)
    t_cold, t_hot = np.full(m, np.nan), np.full(m, np.nan)
    z_cold, z_hot = np.full((m, 2), np.nan), np.full((m, 2), np.nan)
    for j, n_d in enumerate(n_d_vals):
        roots = zc.stable_roots(n_d, n_ne)
        nroot[j] = len(roots)
        if not roots:
            continue
        t_cold[j], t_hot[j] = roots[0], roots[-1]
        z_cold[j] = _z_of_state(zc.state_at_temperature(n_d, n_ne, roots[0]))
        z_hot[j] = z_cold[j] if len(roots) == 1 else _z_of_state(zc.state_at_temperature(n_d, n_ne, roots[-1]))
    return i, nroot, t_cold, t_hot, z_cold, z_hot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    t0 = time.time()
    out = []

    def say(s=""):
        print(s, flush=True)
        out.append(s)

    lnd = np.round(np.arange(DOMAIN_ND[0], DOMAIN_ND[1] + 1e-9, args.step), 6)
    lne = np.round(np.arange(DOMAIN_NNE[0], DOMAIN_NNE[1] + 1e-9, args.step), 6)
    shape = (len(lne), len(lnd))
    nroot = np.zeros(shape, int)
    t_cold, t_hot = np.full(shape, np.nan), np.full(shape, np.nan)
    z_cold, z_hot = np.full(shape + (2,), np.nan), np.full(shape + (2,), np.nan)
    tasks = [(i, 10 ** lne[i], 10 ** lnd) for i in range(len(lne))]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init) as ex:
        for i, nr, tc, th, zcd, zht in ex.map(_row, tasks):
            nroot[i], t_cold[i], t_hot[i], z_cold[i], z_hot[i] = nr, tc, th, zcd, zht

    say("PHASE 2 - P2.4 branch-choice bracket (DESCRIPTIVE)")
    say(f"Grid {len(lnd)} n_D x {len(lne)} n_Ne, spacing {args.step} dec; all other inputs nominal")
    say(f"Points with 0 / 1 / 2+ stable solutions: {np.sum(nroot == 0)} / {np.sum(nroot == 1)} / {np.sum(nroot >= 2)}")

    # ---- regression against the pilot table (package's coldest solution)
    tab = RESULTS / "tables.npz"
    if tab.exists():
        t = np.load(tab)
        ii = np.searchsorted(t["log_nne"], lne)
        jj = np.searchsorted(t["log_nd"], lnd)
        if np.allclose(t["log_nne"][ii], lne) and np.allclose(t["log_nd"][jj], lnd):
            te_tab = t["Te"][np.ix_(ii, jj)]
            rel = np.abs(t_cold / te_tab - 1)
            k0 = int(np.argmin(np.abs(t["fj"] - 1.0)))
            z_tab = t["Nava"][np.ix_(ii, jj)][..., k0] + np.log(np.maximum(t["sT"][np.ix_(ii, jj)][..., k0], 0)
                                                               + t["sC"][np.ix_(ii, jj)][..., k0])
            fin = np.isfinite(z_tab) & np.isfinite(z_cold[..., 0])
            rel_hot = np.abs(t_hot / te_tab - 1)
            same_c = rel < 1e-3
            same_any = same_c | (rel_hot < 1e-3)
            say(f"Regression: package T_e equals one of our stable solutions at {same_any.sum()}/{same_any.size} points "
                f"-> {'PASS' if same_any.all() else 'CHECK'}")
            say(f"            package picked the coldest stable solution at {same_c.sum()}/{same_c.size} points; "
                f"Z (f_j = 1) identical there to {np.max(np.abs(z_tab[fin & same_c] - z_cold[..., 0][fin & same_c])):.0e}")
            miss = np.argwhere(same_any & ~same_c)
            if miss.size:
                say(f"            {len(miss)} point(s) where the package returned the HOTTER solution although a colder "
                    f"stable one exists (its bracketing can step over a newly-born cold valley near the fold):")
                for i, j in miss[:12]:
                    say(f"              n_D {10 ** lnd[j]:.2e}, n_Ne {10 ** lne[i]:.2e}: package {te_tab[i, j]:.1f} eV, "
                        f"coldest stable {t_cold[i, j]:.1f} eV")
        else:
            say("Regression skipped (grid does not line up with results/tables.npz)")

    class _Te:
        def te_at(self, a, b):
            return t_cold

    for k, fj in enumerate(FJ):
        labels, line_c, _, _ = classify_segments(_Te(), lnd, lne, z_cold[..., k])
        lc, cc = lowest_crossing(z_cold[..., k], lne, 0.0)
        lh, ch = lowest_crossing(z_hot[..., k], lne, 0.0)
        say(f"\n[{k + 1}] f_j = {fj} ({'Fig. 3a set-up' if fj == 1.0 else 'Sec. 5.1 set-up'}): Z = 0 line, coldest vs hottest solution")
        say(f"    {'n_D':>9s}  {'segment':7s}  {'bistable band (n_Ne)':>23s}  {'line: coldest':>13s}  {'line: hottest':>13s}  {'shift (dec)':>11s}  {'max Z, hot, in band':>19s}")
        for j in range(len(lnd)):
            if labels[j] == "none":
                continue
            bi = np.flatnonzero(nroot[:, j] >= 2)
            band = f"{10 ** lne[bi[0]]:.1e} - {10 ** lne[bi[-1]]:.1e}" if bi.size else "none"
            zmax = np.nanmax(z_hot[bi, j, k]) if bi.size else np.nan
            hv = f"{10 ** lh[j]:.2e}{'*' if ch[j] else ' '}"
            say(f"    {10 ** lnd[j]:9.2e}  {labels[j]:7s}  {band:>23s}  {10 ** lc[j]:13.2e}  {hv:>13s}  "
                f"{lh[j] - lc[j]:+11.2f}  {zmax:19.1f}")
        for s in ("cliff", "smooth"):
            m = (labels == s) & (ch == 0)
            if m.any():
                d = lh[m] - lc[m]
                say(f"    {s:7s}: shift median {np.median(d):+.2f} dec, range {d.min():+.2f} to {d.max():+.2f} "
                    f"({m.sum()} columns with the hot-solution line inside the map)")
        say("    (* = hot-solution line leaves the map; 'max Z, hot, in band' < 0 means the hot branch is runaway-safe "
            "wherever it exists)")

    np.savez(RESULTS / "p2_branch.npz", log_nd=lnd, log_nne=lne, nroot=nroot, T_cold=t_cold, T_hot=t_hot,
             Z_cold=z_cold, Z_hot=z_hot, fj=FJ)
    make_figure(lnd, lne, nroot, t_cold, z_cold, z_hot)
    say(f"\nSaved results/p2_branch.txt, .npz and figures/p2_branch.png ({(time.time() - t0) / 60:.1f} min)")
    (RESULTS / "p2_branch.txt").write_text("\n".join(out), encoding="utf-8")


def make_figure(lnd, lne, nroot, t_cold, z_cold, z_hot):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True, layout="constrained")
    for k, (ax, fj) in enumerate(zip(axes, FJ)):
        pc = ax.pcolormesh(lnd, lne, np.log10(t_cold), shading="auto", cmap="inferno")
        ax.contourf(lnd, lne, (nroot >= 2).astype(float), levels=[0.5, 1.5], hatches=["//"], colors="none")
        ax.contour(lnd, lne, (nroot >= 2).astype(float), levels=[0.5], colors="white", linewidths=1)
        lc, cc = lowest_crossing(z_cold[..., k], lne, 0.0)
        lh, ch = lowest_crossing(z_hot[..., k], lne, 0.0)
        ax.plot(lnd, np.where(cc == 0, lc, np.nan), "-", color="cyan", lw=2, label="Z = 0, coldest solution (package)")
        ax.plot(lnd, np.where(ch == 0, lh, np.nan), "--", color="lime", lw=2, label="Z = 0, hottest solution")
        ax.plot([], [], color="white", label="bistable band (hatched): two stable T_e")
        ax.set_title(f"Branch bracket, f_j = {fj}")
        ax.set_xlabel("log10 n_D injected [m^-3]")
        ax.legend(fontsize=7, loc="upper left")
    axes[0].set_ylabel("log10 n_Ne injected [m^-3]")
    fig.colorbar(pc, ax=axes, label="log10 T_e [eV], coldest solution")
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "p2_branch.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
