"""
PHASE 2, step 3 QA + first look at U6.

[1] Emulator vs direct package calls at random inputs near the boundary, now including
    U6 (f_PB). Sign agreement is what matters for P(Z > 0). Also checks tau_CQ.
[2] Deterministic U6 sweep (descriptive): the nominal Z = 0 line for f_PB = 0.7 ... 1.4,
    everything else nominal, with the shift per column, by segment.

Run from the project root:  python src/p2_check_u6.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2_common import classify_segments  # noqa: E402
from p2_emulator import ZEmulatorU6, sample_p2  # noqa: E402
from risk_mc import DOMAIN_ND, DOMAIN_NNE, lowest_crossing  # noqa: E402

RESULTS = Path("results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default=str(RESULTS / "tables_u6.npz"))
    ap.add_argument("--k", type=int, default=60, help="number of direct package comparisons")
    ap.add_argument("--seed", type=int, default=20261104)
    args = ap.parse_args()
    out_lines = []

    def say(s=""):
        print(s, flush=True)
        out_lines.append(s)

    emu = ZEmulatorU6(args.table)
    lnd = emu.log_nd[(emu.log_nd >= DOMAIN_ND[0] - 1e-9) & (emu.log_nd <= DOMAIN_ND[1] + 1e-9)]
    lne = emu.log_nne[(emu.log_nne >= DOMAIN_NNE[0] - 1e-9) & (emu.log_nne <= DOMAIN_NNE[1] + 1e-9)]
    say(f"PHASE 2 - step 3 QA. Table {len(emu.log_nd)} n_D x {len(emu.log_nne)} n_Ne x {len(emu.fpb)} f_PB "
        f"{emu.fpb.round(2).tolist()}; temperature solve failures: {emu.n_fail}")

    # ---- [1] direct check
    import zrisk_core as zc
    zc.load_rates()
    rng = np.random.default_rng(args.seed)
    z_nom = emu.nominal(lnd, lne)
    line, code = lowest_crossing(z_nom, lne, 0.0)
    cols = np.flatnonzero(code == 0)
    errs, agree, tau_rel, n = [], 0, [], 0
    for _ in range(args.k):
        j = cols[rng.integers(len(cols))]
        x = sample_p2(rng, 1)
        x = {k: v[0] for k, v in x.items()}
        ld = lnd[j] + np.log10(x["aD"])
        le = line[j] + rng.uniform(-0.3, 0.3) + np.log10(x["aNe"])
        state = zc.plasma_state(10 ** ld, 10 ** le, j_pb=x["fpb"] * zc.J0_AVG)
        if state is None:
            continue
        z_dir = zc.z_value(state, flux_reduction=x["r"], f_j=x["fj"], a_wall=x["aw"], n_t=x["nt"])[0]
        z_emu = float(emu.z(ld, le, x["fpb"], x["fj"], x["aw"], x["nt"], x["r"]))
        t_dir = zc.tau_cq(state, a_wall=x["aw"])
        t_emu = float(emu.tau_at(ld, le, x["fpb"], x["aw"]))
        errs.append(abs(z_dir - z_emu)); agree += (z_dir > 0) == (z_emu > 0)
        tau_rel.append(abs(t_emu / t_dir - 1)); n += 1
    errs, tau_rel = np.array(errs), np.array(tau_rel)
    say(f"\n[1] Emulator vs direct package calls ({n} random points near the boundary, all 7 inputs random)")
    say(f"    Z: median |dZ| = {np.median(errs):.3f}, fraction |dZ| < 1: {np.mean(errs < 1):.2f}, "
        f"max |dZ| = {errs.max():.1f}, sign agreement {agree}/{n} ({100 * agree / n:.0f}%)")
    say(f"    tau_CQ: median relative error {100 * np.median(tau_rel):.1f}%, 90th percentile {100 * np.percentile(tau_rel, 90):.1f}%")
    say("    (pilot table gave ~98% sign agreement; f_PB is interpolated between 0.1-wide levels, so expect a bit lower)")

    # ---- [2] deterministic U6 sweep
    labels, _, _, _ = classify_segments_u6(emu, lnd, lne, z_nom)
    levels = [0.7, 0.85, 1.0, 1.2, 1.4]
    lines = {f: lowest_crossing(emu.nominal(lnd, lne, fpb=f), lne, 0.0) for f in levels}
    say("\n[2] DESCRIPTIVE: nominal Z = 0 line (log10 n_Ne) vs f_PB; segments from the f_PB = 1.0 map")
    say(f"    {'n_D':>9s}  {'segment':7s}  " + "  ".join(f"fPB={f:<4}" for f in levels) + "   shift 0.7->1.4")
    for j in range(len(lnd)):
        if labels[j] == "none" or j % 2:
            continue
        vals = "  ".join(f"{lines[f][0][j]:7.2f}{'*' if lines[f][1][j] else ' '}" for f in levels)
        say(f"    {10 ** lnd[j]:9.2e}  {labels[j]:7s}  {vals}   {lines[1.4][0][j] - lines[0.7][0][j]:+.2f}")
    say("    (* = line leaves the map; every other column shown)")
    for s in ("cliff", "smooth"):
        m = (labels == s) & (lines[0.7][1] == 0) & (lines[1.4][1] == 0)
        if m.any():
            d = lines[1.4][0][m] - lines[0.7][0][m]
            say(f"    {s:7s}: shift 0.7 -> 1.4 median {np.median(d):+.2f} dec, range {d.min():+.2f} to {d.max():+.2f} dec")

    (RESULTS / "p2_check_u6.txt").write_text("\n".join(out_lines), encoding="utf-8")
    print(f"\nSaved {RESULTS / 'p2_check_u6.txt'}")


def classify_segments_u6(emu, lnd, lne, z_nom):
    """Segment rule (p2_common.py), using T_e at f_PB = 1.0 (identical to the pilot table)."""
    class _TeAtNominal:
        def te_at(self, a, b):
            return emu.te_at(a, b, 1.0)
    return classify_segments(_TeAtNominal(), lnd, lne, z_nom)


if __name__ == "__main__":
    main()
