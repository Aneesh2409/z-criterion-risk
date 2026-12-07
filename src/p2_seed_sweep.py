"""
PHASE 2, step P2.1(b): deterministic seed sweep + segment classification (P2.2 rule).

Moves the nominal Z = 0 line by changing ONLY the seeds:
  - photon-flux reduction in {1e2, 1e3, 1e4, 1e5}   (Compton seed scales as 1/reduction)
  - tritium density x {0.5, 1, 2}                    (tritium seed scales with n_T)
and reports how far the line moves, separately for cliff / smooth / wall columns.

Note: the table spacing is 0.05 dec, so shifts below ~0.05 dec are at the resolution limit.

Run from the project root:
  python src/p2_seed_sweep.py             # nominal f_j = 1.0 (paper's Fig. 3a set-up)
  python src/p2_seed_sweep.py --fj 1.4    # on-axis current for runaway dynamics (paper's Sec. 5.1 set-up)
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2_common import classify_segments, print_segments  # noqa: E402
from risk_mc import NOMINAL, RESULTS, TABLE_FILE, ZEmulator, eval_axes, lowest_crossing  # noqa: E402

FLUX = [1e2, 1e3, 1e4, 1e5]
NT_MULT = [0.5, 1.0, 2.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fj", type=float, default=NOMINAL["fj"],
                    help="current-peaking factor for the runaway dynamics (1.0 = paper's Fig. 3a; 1.4 = on-axis, Sec. 5.1)")
    args = ap.parse_args()
    tag = "" if args.fj == NOMINAL["fj"] else f"_fj{args.fj:.2f}".replace(".", "p")
    out_txt = RESULTS / f"p2_seed_sweep{tag}.txt"
    fig_path = Path("figures") / f"p2_seed_sweep{tag}.png"
    fj = args.fj
    lines_out = []

    def say(s=""):
        print(s, flush=True)
        lines_out.append(s)

    emu = ZEmulator(TABLE_FILE)
    lnd, lne = eval_axes(emu)
    n = NOMINAL
    z_nom = emu.z(lnd[None, :], lne[:, None], fj, n["aw"], n["nt"], n["r"])
    labels, line, t_lo, t_hi = classify_segments(emu, lnd, lne, z_nom)

    say("PHASE 2 - P2.1(b) seed sweep and P2.2 segment classification")
    say(f"Current peaking for runaway dynamics f_j = {fj}" + ("" if fj == n["fj"] else "   (NOT the nominal 1.0)"))
    say(f"Table spacing {emu.log_nd[1] - emu.log_nd[0]:.3f} dec; {len(lnd)} n_D columns\n")
    say("[1] Segment classification of the nominal Z = 0 line (rule in p2_common.py)")
    print_segments(lnd, labels, line, t_lo, t_hi, say)
    cl = (labels == "cliff")
    if cl.any():
        say(f"    Paper (Sec. 5.1): Z = 0 follows the 50 eV isotherm for n_D < 1.5e21. "
            f"Our cliff segment ends at n_D = {10 ** lnd[cl].max():.1e}")

    def crossing(r=n["r"], nt=n["nt"]):
        z = emu.z(lnd[None, :], lne[:, None], fj, n["aw"], nt, r)
        return lowest_crossing(z, lne, 0.0)

    flux_lines = {r: crossing(r=r) for r in FLUX}
    nt_lines = {m: crossing(nt=n["nt"] * m) for m in NT_MULT}

    say("\n[2] Z = 0 line (log10 n_Ne) per column under the seed sweep")
    say(f"    {'n_D':>9s}  {'segment':7s}  " + "  ".join(f"r={r:.0e}" for r in FLUX)
        + "   " + "  ".join(f"nT x{m}" for m in NT_MULT))
    for j in range(len(lnd)):
        if labels[j] == "none":
            continue
        fl = "  ".join(f"{flux_lines[r][0][j]:7.2f}{'*' if flux_lines[r][1][j] else ' '}" for r in FLUX)
        nl = "  ".join(f"{nt_lines[m][0][j]:6.2f}{'*' if nt_lines[m][1][j] else ' '}" for m in NT_MULT)
        say(f"    {10 ** lnd[j]:9.2e}  {labels[j]:7s}  {fl}   {nl}")
    say("    (* = line leaves the map in that column; value is the map edge)")

    # shift per decade: flux over 3 decades (1e2 -> 1e5); tritium over log10(4) = 0.6 decades
    ok_f = np.all([flux_lines[r][1] == 0 for r in FLUX], axis=0)
    ok_t = np.all([nt_lines[m][1] == 0 for m in NT_MULT], axis=0)
    slope_f = np.abs(flux_lines[1e2][0] - flux_lines[1e5][0]) / 3.0
    slope_t = np.abs(nt_lines[2.0][0] - nt_lines[0.5][0]) / np.log10(4.0)

    say("\n[3] Line shift per decade of seed change (dec n_Ne per decade), columns with the line inside the map")
    say(f"    {'segment':7s}  {'cols':>4s}  {'flux: median':>12s}  {'flux: max':>9s}  {'tritium: median':>15s}  {'tritium: max':>12s}")
    for s in ("cliff", "smooth", "wall"):
        mf, mt = (labels == s) & ok_f, (labels == s) & ok_t
        if not (labels == s).any():
            continue
        f_med = np.median(slope_f[mf]) if mf.any() else np.nan
        f_max = np.max(slope_f[mf]) if mf.any() else np.nan
        t_med = np.median(slope_t[mt]) if mt.any() else np.nan
        t_max = np.max(slope_t[mt]) if mt.any() else np.nan
        say(f"    {s:7s}  {mf.sum():4d}  {f_med:12.3f}  {f_max:9.3f}  {t_med:15.3f}  {t_max:12.3f}")

    mcl = cl & ok_f
    if mcl.any():
        worst = np.max(slope_f[mcl])
        say(f"\n    Cliff columns: max flux shift {worst:.3f} dec/decade")
    sm = (labels == "smooth") & ok_f
    if mcl.any() and sm.any():
        say(f"    Smooth vs cliff, median flux shift: {np.median(slope_f[sm]):.3f} vs {np.median(slope_f[mcl]):.3f} dec/decade")

    # seeds needed to cross: on the cliff, how big is the jump in Z across the line?
    if cl.any():
        jumps = []
        for j in np.flatnonzero(cl):
            col = z_nom[:, j]
            i = np.flatnonzero(col >= 0.0)[0]
            jumps.append(col[i] - col[i - 1])
        jumps = np.array(jumps)
        say(f"\n[4] Jump in Z across one grid cell at the cliff: median {np.median(jumps):.1f}, "
            f"min {jumps.min():.1f}  -> seeds would need to change by about e^{np.median(jumps):.0f} "
            f"= 10^{np.median(jumps) / np.log(10):.0f} to move the cliff line by one cell")

    out_txt.write_text("\n".join(lines_out), encoding="utf-8")
    np.savez(RESULTS / f"p2_segments{tag}.npz", log_nd=lnd, labels=labels, line=line, t_lo=t_lo, t_hi=t_hi)
    make_figure(emu, lnd, lne, labels, flux_lines, fig_path, fj)
    print(f"\nSaved {out_txt}, results/p2_segments{tag}.npz, {fig_path}")


def make_figure(emu, lnd, lne, labels, flux_lines, fig_path, fj):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    te = emu.te_at(lnd[None, :], lne[:, None])
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    pc = ax.pcolormesh(lnd, lne, np.log10(te), shading="auto", cmap="inferno")
    fig.colorbar(pc, ax=ax, label="log10 T_e [eV] (nominal)")
    styles = {1e2: ":", 1e3: "-", 1e4: "--", 1e5: "-."}
    for r, (v, c) in flux_lines.items():
        vv = np.where(c == 0, v, np.nan)
        ax.plot(lnd, vv, styles[r], color="cyan", lw=1.6, label=f"Z = 0, flux reduction {r:.0e}")
    colors = {"cliff": "lime", "smooth": "white", "wall": "magenta"}
    base = flux_lines[1e3][0]
    for s, col in colors.items():
        m = labels == s
        if m.any():
            ax.scatter(lnd[m], base[m], s=18, color=col, edgecolor="k", zorder=5, label=f"segment: {s}")
    ax.set_xlabel("log10 n_D injected [m^-3]")
    ax.set_ylabel("log10 n_Ne injected [m^-3]")
    ax.set_title(f"PHASE 2 - seed sweep (f_j = {fj}): Z = 0 line vs photon flux, on the T_e map")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig_path.parent.mkdir(exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
