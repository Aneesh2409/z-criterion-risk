"""
Reproduce Zaar et al. (2026) Fig. 1a and Fig. 3a (ITER).

Computes, on a log grid of injected deuterium and neon densities:
  - the equilibrium electron temperature            (compare with their Fig. 1a)
  - Z, analytical and semi-analytical, plus Z using
    the tritium seed only                            (compare with their Fig. 3a)
at nominal inputs (photon flux / 1000, f_j = 1, a_wall = 2.833 m, n_T = 5e19).

Outputs:
  results/nominal_grid.npz   cached grid: re-running reuses it (use --fresh to recompute)
  figures/fig1a_Te.png       temperature map with the paper's 10 / 100 / 1000 eV contours
  figures/fig3a_Z.png        Z map with the Z = 0 contours (analytical, semi-analytical, tritium only)
and prints a table of where Z = 0 sits, for comparison by eye with the paper.

Run from the project root:
  python src/validate_fig3a.py                 # 40 x 40 grid
  python src/validate_fig3a.py --n 20          # quicker, coarser
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zrisk_core as zc  # noqa: E402

RESULTS = Path("results")
FIGURES = Path("figures")
GRID_FILE = RESULTS / "nominal_grid.npz"


def _init_worker():
    zc.load_rates()


def _compute_point(args):
    """One grid point: temperature, then Z three ways."""
    i, j, n_d, n_ne = args
    out = dict(i=i, j=j, Te=np.nan, Z_an=np.nan, Z_semi=np.nan, Z_trit=np.nan,
               Nava_an=np.nan, seedT_an=np.nan, seedC_an=np.nan)
    state = zc.plasma_state(n_d, n_ne)
    if state is None:
        return out
    out["Te"] = state["Te"]
    z_an, nava, s_t, s_c = zc.z_value(state, analytical=True)
    out.update(Z_an=z_an, Nava_an=nava, seedT_an=s_t, seedC_an=s_c)
    z_semi, nava_s, s_t_s, _ = zc.z_value(state, analytical=False)
    out["Z_semi"] = z_semi
    out["Z_trit"] = nava_s + np.log(s_t_s) if s_t_s > 0 else -np.inf  # paper's dotted contour (semi-analytical)
    return out


def compute_grid(n, workers):
    n_d = np.logspace(20, 22, n)
    n_ne = np.logspace(16, 20, n)
    keys = ["Te", "Z_an", "Z_semi", "Z_trit", "Nava_an", "seedT_an", "seedC_an"]
    arrays = {k: np.full((n, n), np.nan) for k in keys}   # [i_ne, j_d]
    jobs = [(i, j, n_d[j], n_ne[i]) for i in range(n) for j in range(n)]
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        for out in ex.map(_compute_point, jobs, chunksize=8):
            for k in keys:
                arrays[k][out["i"], out["j"]] = out[k]
            done += 1
            if done % max(1, len(jobs) // 10) == 0 or done == len(jobs):
                rate = done / (time.time() - t0)
                print(f"  {done}/{len(jobs)} points  ({rate:.1f} pts/s, ~{(len(jobs) - done) / rate / 60:.1f} min left)",
                      flush=True)
    np.savez(GRID_FILE, n_d=n_d, n_ne=n_ne, **arrays)
    return dict(n_d=n_d, n_ne=n_ne, **arrays)


def boundary_table(grid, key):
    """For each n_D column, the lowest n_Ne at which Z crosses from <0 to >=0 (log-interpolated)."""
    n_d, n_ne, z = grid["n_d"], grid["n_ne"], grid[key]
    rows = []
    for j in range(len(n_d)):
        col = z[:, j]
        cross = np.nan
        for i in range(len(n_ne) - 1):
            a, b = col[i], col[i + 1]
            if np.isfinite(b) and b >= 0 and (not np.isfinite(a) or a < 0):
                if np.isfinite(a):
                    f = -a / (b - a)
                    cross = 10 ** (np.log10(n_ne[i]) + f * (np.log10(n_ne[i + 1]) - np.log10(n_ne[i])))
                else:
                    cross = n_ne[i + 1]
                break
            if i == 0 and np.isfinite(a) and a >= 0:
                cross = n_ne[0]   # already unsafe at the lowest neon density
                break
        rows.append(cross)
    return np.array(rows)


def make_figures(grid):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    n_d, n_ne = grid["n_d"], grid["n_ne"]
    X, Y = np.meshgrid(n_d, n_ne)

    # Fig 1a analogue: temperature, colour saturated at 30 eV like the paper
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    pc = ax.pcolormesh(X, Y, np.clip(grid["Te"], 0, 30), cmap="inferno", shading="auto", vmin=0, vmax=30)
    fig.colorbar(pc, ax=ax, label="T_e [eV] (saturated at 30)")
    cs = ax.contour(X, Y, grid["Te"], levels=[10, 100, 1000], colors="0.7", linewidths=1.2)
    ax.clabel(cs, fmt="%d", fontsize=8)
    ax.set(xscale="log", yscale="log", xlabel="n_D [m^-3]", ylabel="n_Ne [m^-3]",
           title="Equilibrium T_e (compare Zaar et al. Fig. 1a)")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig1a_Te.png", dpi=150)
    plt.close(fig)

    # Fig 3a analogue: Z map with Z = 0 contours
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    zplot = np.where(np.isfinite(grid["Z_semi"]), grid["Z_semi"], -40)
    pc = ax.pcolormesh(X, Y, np.clip(zplot, -20, 20), cmap="RdBu_r", shading="auto", vmin=-20, vmax=20)
    fig.colorbar(pc, ax=ax, label="Z (semi-analytical), clipped at +/-20")
    for key, col, ls in [("Z_an", "tab:green", "-"), ("Z_semi", "0.5", "-"), ("Z_trit", "0.85", ":")]:
        z = np.where(np.isfinite(grid[key]), grid[key], -40)
        ax.contour(X, Y, z, levels=[0], colors=col, linestyles=ls, linewidths=2)
    ax.legend(handles=[Line2D([], [], color="tab:green", lw=2, label="Z=0 analytical"),
                       Line2D([], [], color="0.5", lw=2, label="Z=0 semi-analytical"),
                       Line2D([], [], color="0.85", lw=2, ls=":", label="Z=0 tritium seed only")],
              loc="upper left", fontsize=8)
    ax.set(xscale="log", yscale="log", xlabel="n_D [m^-3]", ylabel="n_Ne [m^-3]",
           title="Z criterion, ITER (compare Zaar et al. Fig. 3a)")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig3a_Z.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="grid points per axis")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--fresh", action="store_true", help="ignore the cached grid and recompute")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)

    print("Fixed set-up:")
    print(f"  I_p0 = {zc.IP0 / 1e6:.0f} MA, R = {zc.R0} m, a = {zc.A_MINOR} m, a_wall = {zc.A_WALL} m")
    print(f"  j0 (average) = {zc.J0_AVG / 1e6:.3f} MA/m^2   [paper: 1.19]")
    print(f"  L = {zc.L_SELF * 1e6:.2f} uH,  n_T = n_D,bg = {zc.N_T_NOM:.0e} m^-3")
    print(f"  photon flux = {zc.GAMMA_FLUX_FULL:.0e} / {zc.FLUX_REDUCTION_NOM:.0e} m^-2 s^-1")

    if GRID_FILE.exists() and not args.fresh:
        g = dict(np.load(GRID_FILE))
        if len(g["n_d"]) == args.n:
            print(f"\nUsing cached grid {GRID_FILE} (run with --fresh to recompute)")
            grid = g
        else:
            grid = None
    else:
        grid = None
    if grid is None:
        print(f"\nComputing {args.n} x {args.n} grid with {args.workers} worker(s)...")
        t0 = time.time()
        grid = compute_grid(args.n, args.workers)
        print(f"  done in {(time.time() - t0) / 60:.1f} min -> {GRID_FILE}")

    te = grid["Te"]
    n_fail = int(np.isnan(te).sum())
    print(f"\nTemperature solve failures: {n_fail} of {te.size} points")
    print(f"T_e range: {np.nanmin(te):.2f} - {np.nanmax(te):.0f} eV")

    print("\nWhere Z = 0 sits: lowest n_Ne [m^-3] at which Z >= 0, per n_D column")
    print("(blank = safe over the whole n_Ne range; '<=1e16' = unsafe even at the lowest n_Ne)")
    tabs = {k: boundary_table(grid, k) for k in ["Z_an", "Z_semi", "Z_trit"]}
    print(f"  {'n_D':>9}   {'analytical':>11} {'semi-anal.':>11} {'tritium only':>13}   {'T_e @ boundary':>14}")
    step = max(1, len(grid["n_d"]) // 12)
    for j in list(range(0, len(grid["n_d"]), step)) + [len(grid["n_d"]) - 1]:
        cells = []
        for k in ["Z_an", "Z_semi", "Z_trit"]:
            v = tabs[k][j]
            if not np.isfinite(v):
                cells.append(f"{'':>11}")
            elif v <= grid["n_ne"][0]:
                cells.append(f"{'<=1e16':>11}")
            else:
                cells.append(f"{v:>11.1e}")
        v = tabs["Z_semi"][j]
        te_b = np.interp(np.log10(v), np.log10(grid["n_ne"]), te[:, j]) if np.isfinite(v) else np.nan
        print(f"  {grid['n_d'][j]:>9.1e}   {cells[0]} {cells[1]} {cells[2]:>13}   {te_b:>11.1f} eV")

    # Sample point readout for spot checks
    print("\nSpot checks (nearest grid points):")
    for nd, nne in [(1e20, 1e17), (1e21, 1e18), (3e21, 1e19), (1e22, 1e19)]:
        j = int(np.argmin(abs(np.log10(grid["n_d"]) - np.log10(nd))))
        i = int(np.argmin(abs(np.log10(grid["n_ne"]) - np.log10(nne))))
        print(f"  n_D={grid['n_d'][j]:.1e} n_Ne={grid['n_ne'][i]:.1e}: T_e={te[i, j]:7.2f} eV  "
              f"N_ava={grid['Nava_an'][i, j]:6.2f}  seed_T={grid['seedT_an'][i, j]:.1e}  "
              f"seed_C={grid['seedC_an'][i, j]:.1e}  Z_an={grid['Z_an'][i, j]:7.2f}  Z_semi={grid['Z_semi'][i, j]:7.2f}")

    make_figures(grid)
    print(f"\nSaved {FIGURES / 'fig1a_Te.png'} and {FIGURES / 'fig3a_Z.png'}")
    print("\nREPRODUCTION CHECK (by eye, against the paper):")
    print("  Fig 1a: 10 eV contour from n_Ne ~2e19 at n_D=1e20 sloping down; 100/1000 eV contours bottom-left;")
    print("          a sharp temperature drop (D recombination) near n_D ~ 7e21.")
    print("  Fig 3a: analytical Z=0 at n_Ne ~ 2-5e17 for n_D = 1e20 - 3e21, semi-analytical just above it,")
    print("          rising towards ~1e18 near n_D ~ 7e21, then a vertical wall (everything unsafe) beyond ~8e21;")
    print("          tritium-only contour starting ~1e18 at n_D=1e20 and rising steeply to the top near 8e21.")
    print("  PASS if shapes match and positions agree within ~1.5x in density.")


if __name__ == "__main__":
    main()
