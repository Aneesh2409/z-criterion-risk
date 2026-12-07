"""
PHASE 2, step 3: tables with the new uncertain input U6.

U6 = f_PB, the current density used in the power balance (Ohmic heating = radiation,
Zaar et al. Eq. 3.14), as a multiple of the average j0. The paper uses the average by
convention and notes (Sec. 5.1) that a lower value represents the cold outer plasma and
that the on-axis value (~1.4x) is the alternative. Prior: uniform [0.7, 1.4].

Changing f_PB changes the equilibrium temperature, so everything downstream changes and
the table gains a dimension. For every (n_Ne, n_D, f_PB) this stores, from the package:
  - T_e, free-electron density, Z_eff, and tau_CQ (at the nominal wall radius;
    tau_CQ is exactly proportional to a_wall^2, like N_ava) -- tau_CQ is for step 5;
  - N_ava, tritium seed, Compton seed at the same 9 f_j levels as before (f_j is the
    current density for the RUNAWAY dynamics, U2, independent of f_PB).

Regression check built in: the f_PB = 1.0 slice must reproduce results/tables.npz.

Work is split into (n_Ne row, f_PB level) tasks for good load balance; resumable.

Run from the project root:
  python src/build_tables_u6.py                 # 0.05-dec grid, f_PB step 0.1 (8 levels)
  python src/build_tables_u6.py --workers 16    # if the machine gets too hot / slow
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

RESULTS = Path("results")
FJ_GRID = np.linspace(1.0, 1.4, 9)
FPB_RANGE = (0.7, 1.4)
LOG_ND_RANGE = (19.5, 22.5)
LOG_NNE_RANGE = (15.5, 20.5)


def _init_worker():
    zc.load_rates()


def _task(args):
    """One n_Ne row at one f_PB level, across all n_D."""
    i, k, n_ne, fpb, n_d_vals = args
    m = len(n_d_vals)
    te, tau, nef, zeff = (np.full(m, np.nan) for _ in range(4))
    nava, s_t, s_c = (np.full((m, len(FJ_GRID)), np.nan) for _ in range(3))
    for j, n_d in enumerate(n_d_vals):
        state = zc.plasma_state(n_d, n_ne, j_pb=fpb * zc.J0_AVG)
        if state is None:
            continue
        te[j] = state["Te"]
        nef[j] = float(np.sum(state["Z0"] * state["n_j"]))
        zeff[j] = float(np.sum(state["Z0"] ** 2 * state["n_j"]) / nef[j])
        tau[j] = zc.tau_cq(state)
        nava[j], s_t[j], s_c[j] = zc.terms_over_fj(state, FJ_GRID, analytical=True)
    return i, k, te, tau, nef, zeff, nava, s_t, s_c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=float, default=0.05, help="density grid spacing in decades")
    ap.add_argument("--fpb-step", type=float, default=0.1, help="f_PB grid spacing")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--fresh", action="store_true", help="discard partial progress")
    ap.add_argument("--nd-range", type=float, nargs=2, default=LOG_ND_RANGE)
    ap.add_argument("--nne-range", type=float, nargs=2, default=LOG_NNE_RANGE)
    ap.add_argument("--out", default=str(RESULTS / "tables_u6.npz"))
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    out = Path(args.out)
    partial = out.with_name(out.stem + "_partial.npz")

    log_nd = np.round(np.arange(args.nd_range[0], args.nd_range[1] + 1e-9, args.step), 6)
    log_nne = np.round(np.arange(args.nne_range[0], args.nne_range[1] + 1e-9, args.step), 6)
    fpb = np.round(np.arange(FPB_RANGE[0], FPB_RANGE[1] + 1e-9, args.fpb_step), 6)
    n_d, n_ne = 10.0 ** log_nd, 10.0 ** log_nne
    s3 = (len(log_nne), len(log_nd), len(fpb))
    s4 = s3 + (len(FJ_GRID),)
    print(f"Grid: {len(log_nd)} n_D x {len(log_nne)} n_Ne x {len(fpb)} f_PB levels {fpb.tolist()} "
          f"= {np.prod(s3)} temperature solves; f_j levels {FJ_GRID.round(2).tolist()}")

    te, tau, nef, zeff = (np.full(s3, np.nan) for _ in range(4))
    nava, s_t, s_c = (np.full(s4, np.nan) for _ in range(3))
    done = np.zeros((len(log_nne), len(fpb)), bool)
    if partial.exists() and not args.fresh:
        p = np.load(partial)
        if (np.array_equal(p["log_nd"], log_nd) and np.array_equal(p["log_nne"], log_nne)
                and np.array_equal(p["fpb"], fpb)):
            te, tau, nef, zeff = p["Te"], p["tauCQ"], p["ne_free"], p["Zeff"]
            nava, s_t, s_c, done = p["Nava"], p["sT"], p["sC"], p["done"]
            print(f"Resuming: {done.sum()} of {done.size} tasks already done")

    todo = [(i, k, n_ne[i], fpb[k], n_d) for i in range(len(log_nne)) for k in range(len(fpb)) if not done[i, k]]
    t0 = time.time()

    def save_partial():
        np.savez(partial, log_nd=log_nd, log_nne=log_nne, fpb=fpb, Te=te, tauCQ=tau, ne_free=nef, Zeff=zeff,
                 Nava=nava, sT=s_t, sC=s_c, done=done)

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
        for count, res in enumerate(ex.map(_task, todo, chunksize=1), 1):
            i, k, te_r, tau_r, nef_r, zeff_r, nava_r, st_r, sc_r = res
            te[i, :, k], tau[i, :, k], nef[i, :, k], zeff[i, :, k] = te_r, tau_r, nef_r, zeff_r
            nava[i, :, k], s_t[i, :, k], s_c[i, :, k] = nava_r, st_r, sc_r
            done[i, k] = True
            if count % 25 == 0 or count == len(todo):
                save_partial()
                el = time.time() - t0
                print(f"  {done.sum()}/{done.size} tasks  ({el / 60:.1f} min elapsed, "
                      f"~{el / count * (len(todo) - count) / 60:.1f} min left)", flush=True)

    np.savez(out, log_nd=log_nd, log_nne=log_nne, fpb=fpb, fj=FJ_GRID, Te=te, tauCQ=tau, ne_free=nef, Zeff=zeff,
             Nava=nava, sT=s_t, sC=s_c, a_wall_nom=zc.A_WALL, n_t_nom=zc.N_T_NOM,
             flux_red_nom=zc.FLUX_REDUCTION_NOM)
    print(f"\nSaved {out}")
    print(f"Temperature solve failures: {int(np.isnan(te).sum())} of {te.size}")

    # Regression: the f_PB = 1.0 slice must reproduce the pilot table exactly
    old = RESULTS / "tables.npz"
    k1 = np.flatnonzero(np.isclose(fpb, 1.0))
    if old.exists() and k1.size:
        o = np.load(old)
        if np.array_equal(o["log_nd"], log_nd) and np.array_equal(o["log_nne"], log_nne):
            k1 = k1[0]
            ok = True
            for name, new in [("Te", te[:, :, k1]), ("Nava", nava[:, :, k1]), ("sT", s_t[:, :, k1]),
                              ("sC", s_c[:, :, k1])]:
                same = np.allclose(o[name], new, rtol=1e-12, atol=0, equal_nan=True)
                ok &= same
                print(f"  regression vs pilot table, {name:4s} at f_PB = 1.0: {'identical' if same else 'DIFFERENT'}")
            print("  REGRESSION PASS" if ok else "  REGRESSION FAIL - stop and send me this output")
        else:
            print("  (pilot table has a different grid; regression check skipped)")
    if partial.exists():
        partial.unlink()


if __name__ == "__main__":
    main()
