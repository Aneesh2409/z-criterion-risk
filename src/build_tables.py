"""
Pilot step 1: tabulate the authors' Z-criterion outputs on a grid, for the Monte Carlo.

For every (n_D, n_Ne) grid point this stores, from the Zcriterion package itself:
  - the equilibrium temperature (solved once, at the average current density), and
  - N_ava, the tritium seed and the Compton seed (analytical formulation) at
    9 values of the current-peaking factor f_j in [1.0, 1.4], all at nominal
    photon flux, wall radius and tritium density.

Why this is enough (checked in zrisk_core / risk_mc.py against direct calls):
  - Compton seed is exactly proportional to the photon flux        (U1)
  - N_ava is exactly proportional to a_wall^2; seeds ignore a_wall (U3)
  - tritium seed is exactly proportional to n_T                    (U4)
  - f_j (U2) and the densities (U5) are interpolated from the table.

The grid extends 0.5 decades beyond the plotted domain (n_D 1e20-1e22,
n_Ne 1e16-1e20) so assimilation errors (U5) never fall off the table.

Resumable: progress is saved every few rows to results/tables_partial.npz.

Run from the project root:
  python src/build_tables.py              # 0.05-decade spacing (about 6,000 points)
  python src/build_tables.py --step 0.1   # coarser, ~4x faster
"""

import os

# One thread per worker process. With ~30 worker processes, letting each one
# also spawn BLAS/OpenMP threads just makes them fight over the same cores.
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

RESULTS = Path("results")
TABLE_FILE = RESULTS / "tables.npz"
PARTIAL_FILE = RESULTS / "tables_partial.npz"
FJ_GRID = np.linspace(1.0, 1.4, 9)
LOG_ND_RANGE = (19.5, 22.5)
LOG_NNE_RANGE = (15.5, 20.5)


def _init_worker():
    zc.load_rates()


def _row(args):
    """One row of constant n_Ne: temperature and the f_j tables for every n_D."""
    i, n_ne, n_d_vals = args
    nj = len(n_d_vals)
    te = np.full(nj, np.nan)
    nava = np.full((nj, len(FJ_GRID)), np.nan)
    s_t = np.full((nj, len(FJ_GRID)), np.nan)
    s_c = np.full((nj, len(FJ_GRID)), np.nan)
    for j, n_d in enumerate(n_d_vals):
        state = zc.plasma_state(n_d, n_ne)
        if state is None:
            continue
        te[j] = state["Te"]
        # all 9 f_j levels in one vectorised call (identical to looping zc.z_value)
        nava[j], s_t[j], s_c[j] = zc.terms_over_fj(state, FJ_GRID, analytical=True)
    return i, te, nava, s_t, s_c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=float, default=0.05, help="grid spacing in decades (both axes)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--fresh", action="store_true", help="discard partial progress and restart")
    ap.add_argument("--nd-range", type=float, nargs=2, default=LOG_ND_RANGE, help="log10 n_D range (testing only)")
    ap.add_argument("--nne-range", type=float, nargs=2, default=LOG_NNE_RANGE, help="log10 n_Ne range (testing only)")
    ap.add_argument("--out", default=str(TABLE_FILE), help="output table file")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)

    log_nd = np.round(np.arange(args.nd_range[0], args.nd_range[1] + 1e-9, args.step), 6)
    log_nne = np.round(np.arange(args.nne_range[0], args.nne_range[1] + 1e-9, args.step), 6)
    n_d, n_ne = 10.0 ** log_nd, 10.0 ** log_nne
    shape = (len(log_nne), len(log_nd), len(FJ_GRID))
    print(f"Grid: {len(log_nd)} n_D x {len(log_nne)} n_Ne points ({len(log_nd) * len(log_nne)} total), "
          f"spacing {args.step} decades, f_j levels {FJ_GRID.round(2).tolist()}")

    te = np.full(shape[:2], np.nan)
    nava, s_t, s_c = (np.full(shape, np.nan) for _ in range(3))
    done_rows = np.zeros(len(log_nne), bool)
    if PARTIAL_FILE.exists() and not args.fresh:
        p = np.load(PARTIAL_FILE)
        if np.array_equal(p["log_nd"], log_nd) and np.array_equal(p["log_nne"], log_nne):
            te, nava, s_t, s_c, done_rows = p["Te"], p["Nava"], p["sT"], p["sC"], p["done_rows"]
            print(f"Resuming: {done_rows.sum()} of {len(log_nne)} rows already done")

    todo = [(i, n_ne[i], n_d) for i in range(len(log_nne)) if not done_rows[i]]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
        for count, (i, te_r, nava_r, st_r, sc_r) in enumerate(ex.map(_row, todo), 1):
            te[i], nava[i], s_t[i], s_c[i] = te_r, nava_r, st_r, sc_r
            done_rows[i] = True
            if count % 5 == 0 or count == len(todo):
                np.savez(PARTIAL_FILE, log_nd=log_nd, log_nne=log_nne, Te=te, Nava=nava, sT=s_t, sC=s_c,
                         done_rows=done_rows)
                el = time.time() - t0
                print(f"  {done_rows.sum()}/{len(log_nne)} rows  ({el / 60:.1f} min elapsed, "
                      f"~{el / count * (len(todo) - count) / 60:.1f} min left)", flush=True)

    fails = int(np.isnan(te).sum())
    np.savez(args.out, log_nd=log_nd, log_nne=log_nne, fj=FJ_GRID, Te=te, Nava=nava, sT=s_t, sC=s_c,
             a_wall_nom=zc.A_WALL, n_t_nom=zc.N_T_NOM, flux_red_nom=zc.FLUX_REDUCTION_NOM)
    print(f"\nSaved {args.out}")
    print(f"Temperature solve failures: {fails} of {te.size} points")
    print(f"Compton seed > 0 everywhere: {bool(np.all(s_c[np.isfinite(s_c)] > 0))}")
    print(f"Tritium seed nonzero at {(s_t > 0).mean() * 100:.1f}% of table entries "
          f"(analytical formulation: zero unless E_init exceeds ~34 E_c)")
    if PARTIAL_FILE.exists():
        PARTIAL_FILE.unlink()


if __name__ == "__main__":
    main()
