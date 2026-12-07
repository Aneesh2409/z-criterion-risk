"""
PHASE 2, steps P2.2 + P2.3: full-boundary attribution with six input groups (U1-U6).

For EVERY n_D column where the nominal Z = 0 line crosses inside the map:
  - label the column cliff / smooth / wall (segment rule in p2_common.py, nominal map);
  - put the design point exactly on the nominal line;
  - compute grouped Sobol indices (Saltelli S1, Jansen ST) of
        (a) Z, clipped to [-40, 60]          -> main quantity
        (b) the breach indicator 1[Z > 0]    -> risk itself (reported alongside)
    using the same model evaluations for both.
Then print a segment summary, the "tied" variant
(f_PB = f_j: one current density used for both heating and runaways), and a figure.

Run from the project root (add --fpb-range 0.8 1.4 --tag fpb08 for the U6-range sensitivity):
  python src/p2_attribution.py                       # nominal: sigma = 0.35
  python src/p2_attribution.py --sigma-assim 0.2 --tag sig020   # sensitivity
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2_common import classify_segments  # noqa: E402
from p2_emulator import GROUPS_P2, INPUT_ORDER_P2, ZEmulatorU6, from_unit_p2  # noqa: E402
from risk_mc import DOMAIN_ND, DOMAIN_NNE, Z_CLIP, lowest_crossing  # noqa: E402

RESULTS = Path("results")
FIGURES = Path("figures")
SHORT = {"U1 flux reduction": "U1", "U2 current peaking": "U2", "U3 wall radius": "U3",
         "U4 tritium density": "U4", "U5 assimilation": "U5", "U6 power-balance j": "U6"}


def sobol_multi(f, n, rng, groups, order, n_boot=100):
    """
    Grouped Sobol for several outputs from the same evaluations.
    f maps (N, len(order)) uniforms -> (N, n_out). Returns S1, ST, ST_lo, ST_hi arrays
    of shape (n_groups, n_out), plus the output variances.
    """
    a = np.clip(rng.random((n, len(order))), 1e-12, 1 - 1e-12)
    b = np.clip(rng.random((n, len(order))), 1e-12, 1 - 1e-12)
    fa, fb = f(a), f(b)
    var = np.var(np.concatenate([fa, fb]), axis=0)
    safe = np.where(var > 0, var, np.nan)
    G, K = len(groups), fa.shape[1]
    s1, st, lo, hi = (np.full((G, K), np.nan) for _ in range(4))
    boot_idx = [rng.integers(0, n, n) for _ in range(n_boot)]
    for g, keys in enumerate(groups.values()):
        ab = a.copy()
        cols = [order.index(k) for k in keys]
        ab[:, cols] = b[:, cols]
        fab = f(ab)
        s1[g] = np.mean(fb * (fab - fa), axis=0) / safe
        terms = 0.5 * (fa - fab) ** 2
        st[g] = np.mean(terms, axis=0) / safe
        boots = np.array([np.mean(terms[idx], axis=0) for idx in boot_idx]) / safe
        lo[g], hi[g] = np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0)
    return s1, st, lo, hi, var


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default=str(RESULTS / "tables_u6.npz"))
    ap.add_argument("--sobol-n", type=int, default=8192, help="base sample size (default 8192)")
    ap.add_argument("--sigma-assim", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=20261105)
    ap.add_argument("--fpb-range", type=float, nargs=2, default=[0.7, 1.4],
                    help="U6 prior range (nominal 0.7 1.4; anything else is a sensitivity run)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    tag = f"_{args.tag}" if args.tag else ""
    sig = args.sigma_assim
    fr = tuple(args.fpb_range)
    t0 = time.time()
    out_lines = []

    def say(s=""):
        print(s, flush=True)
        out_lines.append(s)

    emu = ZEmulatorU6(args.table)
    lnd = emu.log_nd[(emu.log_nd >= DOMAIN_ND[0] - 1e-9) & (emu.log_nd <= DOMAIN_ND[1] + 1e-9)]
    lne = emu.log_nne[(emu.log_nne >= DOMAIN_NNE[0] - 1e-9) & (emu.log_nne <= DOMAIN_NNE[1] + 1e-9)]
    z_nom = emu.nominal(lnd, lne)

    class _TeNominal:   # segment rule uses T_e of the nominal map (f_PB = 1.0)
        def te_at(self, a, b):
            return emu.te_at(a, b, 1.0)

    labels, line, t_lo, t_hi = classify_segments(_TeNominal(), lnd, lne, z_nom)
    cols = np.flatnonzero(labels != "none")
    say("PHASE 2 - P2.2 + P2.3: full-boundary attribution, six input groups")
    say(f"Table {args.table}; sigma(ln) assimilation = {sig}"
        + ("" if sig == 0.35 else "   <-- SENSITIVITY RUN, not the nominal prior"))
    say(f"U6 (power-balance current) prior: uniform {fr[0]}-{fr[1]} x average"
        + ("" if fr == (0.7, 1.4) else "   <-- SENSITIVITY RUN, not the nominal prior"))
    say(f"{len(cols)} boundary columns: " + ", ".join(f"{s} {np.sum(labels == s)}" for s in ("cliff", "smooth", "wall")))
    say(f"Sobol base N = {args.sobol_n}; outputs: Z clipped to {Z_CLIP} and 1[Z > 0] (risk)")

    rng = np.random.default_rng(args.seed)
    G = list(GROUPS_P2)
    n_cols = len(lnd)
    ST = np.full((len(G), n_cols, 2), np.nan)
    S1 = np.full_like(ST, np.nan)
    LO, HI = np.full_like(ST, np.nan), np.full_like(ST, np.nan)
    VAR = np.full((n_cols, 2), np.nan)
    PZ = np.full(n_cols, np.nan)

    for j in cols:
        ld0, le0 = lnd[j], line[j]

        def f(u, ld0=ld0, le0=le0):
            x = from_unit_p2(u, sig, fr)
            z = emu.z(ld0 + np.log10(x["aD"]), le0 + np.log10(x["aNe"]), x["fpb"], x["fj"], x["aw"], x["nt"], x["r"])
            return np.stack([np.clip(z, *Z_CLIP), (z > 0).astype(float)], axis=1)

        s1, st, lo, hi, var = sobol_multi(f, args.sobol_n, rng, GROUPS_P2, INPUT_ORDER_P2)
        S1[:, j], ST[:, j], LO[:, j], HI[:, j], VAR[j] = s1, st, lo, hi, var
        PZ[j] = np.mean(f(np.clip(rng.random((4000, len(INPUT_ORDER_P2))), 1e-12, 1 - 1e-12))[:, 1])

    # ---- per-column table
    say("\n[1] Total-effect indices ST of Z at every boundary column (design point on the nominal line)")
    head = "  ".join(f"{SHORT[g]:>5s}" for g in G)
    say(f"    {'n_D':>9s}  {'segment':7s}  {'n_Ne':>8s}  {head}   dominant | risk: dominant  P(Z>0)")
    dom_z = np.full(n_cols, "", dtype=object)
    dom_i = np.full(n_cols, "", dtype=object)
    for j in cols:
        dom_z[j] = SHORT[G[int(np.nanargmax(ST[:, j, 0]))]]
        dom_i[j] = SHORT[G[int(np.nanargmax(ST[:, j, 1]))]]
        vals = "  ".join(f"{ST[g, j, 0]:5.2f}" for g in range(len(G)))
        say(f"    {10 ** lnd[j]:9.2e}  {labels[j]:7s}  {10 ** line[j]:8.2e}  {vals}   {dom_z[j]:>8s} | "
            f"{dom_i[j]:>14s}  {PZ[j]:6.2f}")

    say("\n    Segment medians of ST (Z | risk indicator):")
    for s in ("cliff", "smooth", "wall"):
        m = labels == s
        if not m.any():
            continue
        zs = "  ".join(f"{SHORT[g]} {np.nanmedian(ST[gi, m, 0]):.2f}" for gi, g in enumerate(G))
        rs = "  ".join(f"{SHORT[g]} {np.nanmedian(ST[gi, m, 1]):.2f}" for gi, g in enumerate(G))
        say(f"    {s:7s} Z   : {zs}")
        say(f"    {s:7s} risk: {rs}")

    # ---- segment summary
    iU = {SHORT[g]: i for i, g in enumerate(G)}
    say("\n[2] SEGMENT SUMMARY (total-effect indices of Z)")
    cl, sm = labels == "cliff", labels == "smooth"
    if cl.any():
        ok = (ST[iU["U5"], cl, 0] + ST[iU["U6"], cl, 0] >= 0.5) & (ST[iU["U2"], cl, 0] <= 0.2)
        say(f"    cliff : U5 + U6 >= 0.5 and U2 <= 0.2 in {ok.sum()}/{cl.sum()} columns")
        u14 = (ST[iU["U1"], cl, 0] < 0.1) & (ST[iU["U4"], cl, 0] < 0.1)
        say(f"    cliff : U1 and U4 < 0.1 in {u14.sum()}/{cl.sum()} columns")
    if sm.any():
        top = np.array([dom_z[j] for j in np.flatnonzero(sm)])
        say("    smooth: largest index per column: " + ", ".join(f"{u} {np.sum(top == u)}" for u in sorted(set(top))))
    if not (labels == "wall").any():
        say("    wall  : no wall columns")
    if cl.any():
        u6 = ST[iU["U6"], cl, 0]
        say(f"    cliff : U6 ST >= 0.2 in {np.sum(u6 >= 0.2)}/{cl.sum()} columns")
    u6all = ST[iU["U6"], cols, 0]
    say(f"    U6 ST range over all boundary columns: {np.nanmin(u6all):.2f} to {np.nanmax(u6all):.2f}")

    # ---- tied variant
    say("\n[3] TIED VARIANT (P2.3): one current density for heating and runaways, f_PB = f_j")
    say("    Deterministic Z = 0 line (log10 n_Ne), everything else nominal:")
    combos = [("avg/avg (Fig. 3a)", 1.0, 1.0), ("avg/on-axis (Sec. 5.1)", 1.0, 1.4), ("on-axis/on-axis (tied)", 1.4, 1.4)]
    clines = {name: lowest_crossing(emu.nominal(lnd, lne, fpb=fp, fj=fj), lne, 0.0) for name, fp, fj in combos}
    say(f"    {'n_D':>9s}  {'segment':7s}  " + "  ".join(f"{c[0]:>24s}" for c in combos))
    for j in cols[::2]:
        say(f"    {10 ** lnd[j]:9.2e}  {labels[j]:7s}  "
            + "  ".join(f"{clines[c[0]][0][j]:23.2f}{'*' if clines[c[0]][1][j] else ' '}" for c in combos))
    say("    (heating/runaway current; * = leaves the map; every other column shown)")
    groups_t = {k: v for k, v in GROUPS_P2.items() if k != "U6 power-balance j"}
    groups_t = {("U2=U6 tied current" if k == "U2 current peaking" else k): v for k, v in groups_t.items()}
    st_t = np.full((len(groups_t), n_cols), np.nan)
    for j in cols:
        ld0, le0 = lnd[j], line[j]

        def ft(u, ld0=ld0, le0=le0):
            x = from_unit_p2(u, sig, fr)
            z = emu.z(ld0 + np.log10(x["aD"]), le0 + np.log10(x["aNe"]), x["fj"], x["fj"], x["aw"], x["nt"], x["r"])
            return np.clip(z, *Z_CLIP)[:, None]

        _, st, _, _, _ = sobol_multi(ft, args.sobol_n // 2, rng, groups_t, INPUT_ORDER_P2, n_boot=20)
        st_t[:, j] = st[:, 0]
    say("    Tied-variant ST of Z, segment medians:")
    for s in ("cliff", "smooth"):
        m = labels == s
        if m.any():
            say(f"    {s:7s}: " + "  ".join(f"{k.split()[0]} {np.nanmedian(st_t[gi, m]):.2f}"
                                          for gi, k in enumerate(groups_t)))

    np.savez(RESULTS / f"p2_attribution{tag}.npz", log_nd=lnd, labels=labels, line=line, groups=np.array(G),
             S1=S1, ST=ST, ST_lo=LO, ST_hi=HI, var=VAR, p_breach=PZ, st_tied=st_t, sigma=sig)
    (RESULTS / f"p2_attribution{tag}.txt").write_text("\n".join(out_lines), encoding="utf-8")
    make_figure(emu, lnd, lne, labels, line, ST, G, sig, FIGURES / f"p2_attribution{tag}.png")
    say(f"\nSaved results/p2_attribution{tag}.txt, .npz and figures/p2_attribution{tag}.png "
        f"({(time.time() - t0) / 60:.1f} min)")
    (RESULTS / f"p2_attribution{tag}.txt").write_text("\n".join(out_lines), encoding="utf-8")


def make_figure(emu, lnd, lne, labels, line, ST, G, sig, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"U1": "#888888", "U2": "#d62728", "U3": "#9467bd", "U4": "#bcbd22", "U5": "#1f77b4", "U6": "#ff7f0e"}
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 9), gridspec_kw=dict(height_ratios=[3, 2]), sharex=True,
                                   layout="constrained")
    te = emu.te_at(lnd[None, :], lne[:, None], 1.0)
    pc = ax1.pcolormesh(lnd, lne, np.log10(te), shading="auto", cmap="Greys_r", alpha=0.7)
    fig.colorbar(pc, ax=ax1, label="log10 T_e [eV], nominal", fraction=0.04)
    cols = np.flatnonzero(labels != "none")
    for j in cols:
        g = SHORT[G[int(np.nanargmax(ST[:, j, 0]))]]
        ax1.scatter(lnd[j], line[j], s=55, color=colors[g], edgecolor="k",
                    marker="o" if labels[j] == "cliff" else "s", zorder=5)
    for g, c in colors.items():
        ax1.scatter([], [], color=c, edgecolor="k", s=55, label=f"dominant: {g}")
    ax1.scatter([], [], color="w", edgecolor="k", marker="o", label="cliff column")
    ax1.scatter([], [], color="w", edgecolor="k", marker="s", label="smooth column")
    ax1.set_ylabel("log10 n_Ne injected [m^-3]")
    ax1.set_title(f"Which uncertainty controls the Z = 0 boundary (sigma = {sig})")
    ax1.legend(fontsize=7, loc="upper right", ncol=2)
    for gi, g in enumerate(G):
        s = SHORT[g]
        ax2.plot(lnd[cols], ST[gi, cols, 0], "-o", ms=3, color=colors[s], label=s)
    edge = [lnd[j] for j in cols if labels[j] == "cliff"]
    if edge:
        ax2.axvspan(lnd[cols][0] - 0.025, max(edge) + 0.025, color="0.9", zorder=0)
        ax2.text(lnd[cols][0], 1.02, "cliff", fontsize=8)
    ax2.set_ylim(0, 1.08)
    ax2.set_ylabel("total-effect index ST of Z")
    ax2.set_xlabel("log10 n_D injected [m^-3]")
    ax2.legend(fontsize=7, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
