"""
PHASE 2, step P2.6 (part 2): calibration of the 0D criterion against Zaar et al.'s own 1D DREAM
runs (Fig. 5a, ITER), using the curves extracted by p2_extract_fig5.py.

[0] Check of the extraction and of our set-up: our Z = 0 line with the paper's Sec. 5.1 choice
    (average j for heating, on-axis j ~ 1.41x for runaways) vs their plotted green line.
[1] Deterministic lines vs the 1D DREAM "1% conversion" edge, for three ways of turning the
    current profile into the two 0D current densities:
        avg/avg (Fig. 3a), avg/on-axis (Sec. 5.1, the paper's choice), on-axis/on-axis (tied).
[2] Coverage: band from the model-form inputs only
    (U2 runaway current ~ U[1.0, 1.4], U6 heating current ~ U[0.7, 1.4]; densities, flux,
    wall, tritium at nominal). A column is covered if the 1D edge lies between the
    P(Z>0) = 5% and 95% lines.
[3] DESCRIPTIVE: "implied" heating current on the cliff (via tolerable n_Ne ~ j_PB^2), and the
    single (heating, runaway) pair that best matches the 1D edge (n_D <= 2e21).

Run from the project root:   python src/p2_calibrate.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2_common import classify_segments  # noqa: E402
from p2_emulator import NOMINAL_P2, ZEmulatorU6  # noqa: E402
from risk_mc import lowest_crossing  # noqa: E402

RESULTS, FIGURES = Path("results"), Path("figures")
ON_AXIS = 1.41          # j(0)/<j> for the paper's profile (1 - r^2/a^2)^0.41  ->  1 + 0.41
LNE = np.round(np.arange(16.0, 20.0 + 1e-9, 0.05), 6)
EDGE = 16.0 + 0.03      # a 1D edge at the bottom of the map means "runaways all the way down"


def line_for(emu, lnd, fpb, fj):
    z = emu.nominal(lnd, LNE, fpb=fpb, fj=min(fj, emu.fj[-1]))
    return lowest_crossing(z, LNE, 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default=str(RESULTS / "tables_u6.npz"))
    ap.add_argument("--ref", default=str(RESULTS / "fig5a_reference.npz"))
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261107)
    args = ap.parse_args()
    out = []

    def say(s=""):
        print(s, flush=True)
        out.append(s)

    emu = ZEmulatorU6(args.table)
    r = np.load(args.ref, allow_pickle=True)
    lnd, ref = r["log_nd"], r["ref_1pct"]
    green = r["z0_analytical"]
    inside = np.isfinite(ref) & (ref > EDGE)
    say("PHASE 2 - P2.6 calibration against Zaar et al. Fig. 5a (1D DREAM, ITER)")
    say(f"1D edge inside the map in {inside.sum()} of {len(lnd)} columns "
        f"(n_D {10 ** lnd[inside].min():.1e}-{10 ** lnd[inside].max():.1e}); beyond that the 1D runs show "
        f"runaways down to the bottom of the map")

    # ---- [0] set-up / extraction check
    sec51, c51 = line_for(emu, lnd, 1.0, ON_AXIS)
    ok = np.isfinite(green) & (c51 == 0)
    d = sec51[ok] - green[ok]
    say(f"\n[0] Check: our Sec. 5.1 line (heating avg, runaways {ON_AXIS}x; f_j capped at the table's {emu.fj[-1]}) "
        f"vs their plotted analytical Z = 0 line: median |difference| {np.median(np.abs(d)):.3f} dec, "
        f"max {np.max(np.abs(d)):.3f} dec over {ok.sum()} columns")

    # ---- [1] deterministic lines
    combos = [("avg/avg (Fig. 3a)", 1.0, 1.0), ("avg/on-axis (Sec. 5.1)", 1.0, ON_AXIS),
              ("on-axis/on-axis (tied)", ON_AXIS, ON_AXIS)]
    lines = {n: line_for(emu, lnd, fp, fj) for n, fp, fj in combos}
    z_sec51 = emu.nominal(lnd, LNE, fpb=1.0, fj=min(ON_AXIS, emu.fj[-1]))

    class _Te:
        def te_at(self, a, b):
            return emu.te_at(a, b, 1.0)

    labels = classify_segments(_Te(), lnd, LNE, z_sec51)[0]
    say("\n[1] 1D DREAM 1% edge vs the criterion's Z = 0 line (log10 n_Ne; difference = criterion - 1D,"
        " negative = criterion more cautious)")
    say(f"    {'n_D':>9s}  {'segment':7s}  {'1D edge':>7s}  " + "  ".join(f"{n:>24s}" for n, _, _ in combos))
    for j in range(len(lnd)):
        if not inside[j] or j % 2:
            continue
        vals = "  ".join(f"{lines[n][0][j]:7.2f} ({lines[n][0][j] - ref[j]:+.2f})".rjust(24) for n, _, _ in combos)
        say(f"    {10 ** lnd[j]:9.2e}  {labels[j]:7s}  {ref[j]:7.2f}  {vals}")
    for rng_name, m in [("all columns with the 1D edge in the map", inside),
                        ("n_D <= 2e21", inside & (lnd <= np.log10(2e21) + 1e-9))]:
        say(f"    RMS difference, {rng_name}: " + ", ".join(
            f"{n.split(' (')[0]} {np.sqrt(np.mean((lines[n][0][m] - ref[m]) ** 2)):.2f} dec" for n, _, _ in combos))

    # ---- [2] coverage band
    rng = np.random.default_rng(args.seed)
    fj_s = rng.uniform(1.0, 1.4, args.samples)
    fpb_s = rng.uniform(0.7, 1.4, args.samples)
    p = np.zeros((len(LNE), len(lnd)))
    for a in range(0, args.samples, 200):
        sl = slice(a, a + 200)
        z = emu.z(lnd[None, None, :], LNE[None, :, None], fpb_s[sl, None, None], fj_s[sl, None, None],
                  NOMINAL_P2["aw"], NOMINAL_P2["nt"], NOMINAL_P2["r"])
        p += (z > 0).sum(axis=0)
    p /= args.samples
    lo, clo = lowest_crossing(p, LNE, 0.05)
    hi, chi = lowest_crossing(p, LNE, 0.95)
    cov = (ref >= lo - 1e-9) & (ref <= hi + 1e-9)
    say("\n[2] Coverage: is the 1D edge inside the model-form band (P(Z>0) from 5% to 95%)?")
    say("    (band from runaway current U[1.0, 1.4] and heating current U[0.7, 1.4] only)")
    for j in range(len(lnd)):
        if inside[j] and not j % 2:
            say(f"    {10 ** lnd[j]:9.2e}  band {lo[j]:.2f}-{hi[j]:.2f}   1D edge {ref[j]:.2f}   "
                f"{'covered' if cov[j] else ('ABOVE band' if ref[j] > hi[j] else 'BELOW band')}")
    for rng_name, m in [("PRIMARY - all columns with the 1D edge in the map", inside),
                        ("secondary - n_D <= 2e21 (excluding the high-n_D region)", inside & (lnd <= np.log10(2e21) + 1e-9))]:
        c = cov[m].mean()
        say(f"    coverage, {rng_name}: {cov[m].sum()}/{m.sum()} = {c:.2f}")

    # ---- [3] descriptive: implied heating current on the cliff, best single pair
    say("\n[3] DESCRIPTIVE")
    # base must be ON the cliff in every cliff column: use the Sec. 5.1 line, whose own map defined the
    # cliff labels (the avg/avg line leaves the cliff at ~6e20, so it cannot be used beyond that)
    base, bcode = lines["avg/on-axis (Sec. 5.1)"]
    cl = inside & (labels == "cliff") & (bcode == 0)
    if cl.any():
        imp = 10 ** ((ref[cl] - base[cl]) / 2)
        for j in np.flatnonzero(cl)[::2]:
            say(f"      n_D {10 ** lnd[j]:.2e}: implied heating current {10 ** ((ref[j] - base[j]) / 2):.2f}x average")
        say(f"    Implied heating current on the cliff (tolerable n_Ne ~ j_PB^2): median {np.median(imp):.2f}x average, "
            f"range {imp.min():.2f}-{imp.max():.2f}x over {cl.sum()} cliff columns (on-axis = {ON_AXIS}x)")
    m = inside & (lnd <= np.log10(2e21) + 1e-9)
    best, grid = (np.inf, None, None), []
    for fp in np.round(np.arange(0.7, 1.4 + 1e-9, 0.05), 3):
        for fj in np.round(np.arange(1.0, 1.4 + 1e-9, 0.05), 3):
            ln, _ = line_for(emu, lnd, fp, fj)
            rms = np.sqrt(np.mean((ln[m] - ref[m]) ** 2))
            grid.append((fp, fj, rms))
            if rms < best[0]:
                best = (rms, fp, fj)
    grid = np.array(grid)
    near = grid[grid[:, 2] <= best[0] + 0.02]
    say(f"    Best single pair over n_D <= 2e21: heating {best[1]:.2f}x, runaways {best[2]:.2f}x average, RMS {best[0]:.2f} dec")
    say(f"    Pairs within 0.02 dec of the best: heating {near[:, 0].min():.2f}-{near[:, 0].max():.2f}x, "
        f"runaways {near[:, 1].min():.2f}-{near[:, 1].max():.2f}x ({len(near)} pairs)")
    say("    (fitted values are EFFECTIVE parameters: they absorb every other 0D-vs-1D difference)")

    np.savez(RESULTS / "p2_calibrate.npz", log_nd=lnd, ref=ref, band_lo=lo, band_hi=hi, covered=cov,
             **{f"line_{i}": lines[n][0] for i, (n, _, _) in enumerate(combos)}, fit_grid=grid)
    make_figure(lnd, ref, inside, lo, hi, lines, combos, green)
    (RESULTS / "p2_calibrate.txt").write_text("\n".join(out), encoding="utf-8")
    print("\nSaved results/p2_calibrate.txt, .npz and figures/p2_calibrate.png")


def make_figure(lnd, ref, inside, lo, hi, lines, combos, green):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5.5), layout="constrained")
    ax.fill_between(lnd, lo, hi, color="0.85", label="model-form band (P(Z>0) 5%-95%)")
    cols = ["tab:blue", "tab:red", "tab:green"]
    for (n, _, _), c in zip(combos, cols):
        v, code = lines[n]
        ax.plot(lnd, np.where(code == 0, v, np.nan), "-", color=c, lw=1.6, label=f"criterion Z = 0, {n}")
    ax.plot(lnd, green, ":", color="k", lw=1, label="their plotted Z = 0 (Fig. 5a, analytical)")
    ax.plot(lnd[inside], ref[inside], "ko", ms=4, label="1D DREAM 1% edge (extracted from Fig. 5a)")
    ax.plot(lnd[~inside & np.isfinite(ref)], ref[~inside & np.isfinite(ref)], "kv", ms=4,
            label="1D: runaways down to the map edge")
    ax.set_xlabel("log10 n_D injected [m^-3]")
    ax.set_ylabel("log10 n_Ne injected [m^-3]")
    ax.set_ylim(15.9, 18.6)
    ax.set_title("PHASE 2 - criterion vs Zaar et al.'s 1D DREAM runs (ITER, Fig. 5a)")
    ax.legend(fontsize=7, loc="upper right")
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "p2_calibrate.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
