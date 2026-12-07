"""
PHASE 2, step P2.5: joint feasibility and value of information, reported at
sigma = 0.2 / 0.35 / 0.5, plus the sigma* at which the best design first reaches 95%.

A design d = (target n_D, target n_Ne) SUCCEEDS in one Monte Carlo draw if BOTH
    Z <= 0                         (no significant runaway beam), and
    50 ms <= tau_CQ <= 150 ms      (current quench inside the ITER window,
                                    as used by Pusztai et al. 2023, arXiv:2302.01260)
P_joint(d) = probability of success over all six uncertain input groups U1-U6.

Realistic design region: n_D in [1e21, 1e22], any n_Ne on the map.

Value of information for input group i (expected value of perfect information, EVPI):
    EVPI_i = E over x_i [ max_d P_joint(d | x_i) ]  -  max_d P_joint(d)
i.e. how much better the best design could do if you learned X_i before choosing.
Estimated by splitting the draws into 9 bins of X_i (U5, two inputs, uses 3 x 3 bins).
Because taking a max over many noisy estimates is biased upwards, a NULL control is run
with 9 random bins that carry no information; EVPI is reported minus that null.

Caveat: tau_CQ is the package's 0D cylindrical estimate at a frozen
temperature; trust orderings and contrasts more than absolute milliseconds.

Run from the project root:   python src/p2_joint.py
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2_emulator import GROUPS_P2, INPUT_ORDER_P2, NOMINAL_P2, ZEmulatorU6, from_unit_p2  # noqa: E402

RESULTS = Path("results")
FIGURES = Path("figures")
TAU_WIN = (0.050, 0.150)            # s
REGION_ND = (21.0, 22.0)            # log10 n_D
MAP_ND, MAP_NNE, STEP = (20.0, 22.0), (16.0, 20.0), 0.05
PUSZTAI_OPT = (np.log10(1e22), np.log10(3e18))
SIGMAS_MAIN = [0.2, 0.35, 0.5]
SIGMAS_SCAN = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]


def axis(lo, hi):
    return np.round(np.arange(lo, hi + 1e-9, STEP), 6)


def evaluate(emu, des_nd, des_ne, x, chunk=60):
    """Return Z<=0, tau<50ms, tau>150ms indicator arrays, shape (n_designs, n_samples)."""
    nd_off, ne_off = np.log10(x["aD"]), np.log10(x["aNe"])
    n_d = len(des_nd)
    ok_z = np.zeros((n_d, len(nd_off)), bool)
    fast, slow = np.zeros_like(ok_z), np.zeros_like(ok_z)
    for a in range(0, n_d, chunk):
        sl = slice(a, a + chunk)
        ld = des_nd[sl, None] + nd_off[None, :]
        le = des_ne[sl, None] + ne_off[None, :]
        z = emu.z(ld, le, x["fpb"][None, :], x["fj"][None, :], x["aw"][None, :], x["nt"][None, :], x["r"][None, :])
        tau = emu.tau_at(ld, le, x["fpb"][None, :], x["aw"][None, :])
        ok_z[sl], fast[sl], slow[sl] = z <= 0, tau < TAU_WIN[0], tau > TAU_WIN[1]
    return ok_z, fast, slow


def best(success, cols=None):
    p = success.mean(axis=1) if cols is None else success[:, cols].mean(axis=1)
    k = int(np.argmax(p))
    return p[k], k


def info_value(success, bins):
    """E over bins of the best conditional P, weighted by bin size."""
    total, n = 0.0, success.shape[1]
    for b in np.unique(bins):
        cols = np.flatnonzero(bins == b)
        total += best(success, cols)[0] * len(cols) / n
    return total


def group_bins(u, keys):
    cols = [INPUT_ORDER_P2.index(k) for k in keys]
    if len(cols) == 1:
        return np.minimum((u[:, cols[0]] * 9).astype(int), 8)
    a = np.minimum((u[:, cols[0]] * 3).astype(int), 2)
    b = np.minimum((u[:, cols[1]] * 3).astype(int), 2)
    return a * 3 + b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default=str(RESULTS / "tables_u6.npz"))
    ap.add_argument("--samples", type=int, default=12000, help="Monte Carlo draws per sigma (region + VOI)")
    ap.add_argument("--scan-samples", type=int, default=4000, help="draws per sigma in the sigma* scan")
    ap.add_argument("--seed", type=int, default=20261106)
    args = ap.parse_args()
    t0 = time.time()
    out = []

    def say(s=""):
        print(s, flush=True)
        out.append(s)

    emu = ZEmulatorU6(args.table)
    rng = np.random.default_rng(args.seed)
    lnd_r = axis(*REGION_ND)
    lne = axis(*MAP_NNE)
    DND, DNE = np.meshgrid(lnd_r, lne, indexing="ij")
    des_nd, des_ne = DND.ravel(), DNE.ravel()

    say("PHASE 2 - P2.5 joint feasibility and value of information")
    say(f"Success = Z <= 0 AND {1e3 * TAU_WIN[0]:.0f} ms <= tau_CQ <= {1e3 * TAU_WIN[1]:.0f} ms; "
        f"design region n_D 1e21-1e22 ({len(lnd_r)} x {len(lne)} = {len(des_nd)} designs); "
        f"{args.samples} draws per sigma; U6 prior 0.7-1.4")

    # ---- 0. deterministic picture at nominal inputs
    nom = {k: np.array([v]) for k, v in NOMINAL_P2.items()}
    zok, fa, sl = evaluate(emu, des_nd, des_ne, nom)
    feas = (zok & ~fa & ~sl)[:, 0]
    say(f"\n[0] Nominal inputs (no uncertainty): {feas.mean() * 100:.1f}% of the design region satisfies both "
        f"(Z <= 0: {zok.mean() * 100:.0f}%, tau in window: {(~fa & ~sl).mean() * 100:.0f}%)")
    if feas.any():
        say(f"    feasible designs span n_D {10 ** des_nd[feas].min():.1e}-{10 ** des_nd[feas].max():.1e}, "
            f"n_Ne {10 ** des_ne[feas].min():.1e}-{10 ** des_ne[feas].max():.1e}")

    groups = dict(GROUPS_P2)
    groups["(extra) U2+U6 current profile"] = ["fj", "fpb"]
    res = {}
    say("\n[1] Best design in the region, by assimilation accuracy sigma")
    for sig in SIGMAS_MAIN:
        u = np.clip(rng.random((args.samples, len(INPUT_ORDER_P2))), 1e-12, 1 - 1e-12)
        x = from_unit_p2(u, sig)
        zok, fast, slow = evaluate(emu, des_nd, des_ne, x)
        succ = zok & ~fast & ~slow
        p_best, k = best(succ)
        se = np.sqrt(p_best * (1 - p_best) / args.samples)
        say(f"    sigma = {sig}: max P_joint = {p_best:.3f} (+/- {se:.3f}) at n_D {10 ** des_nd[k]:.2e}, "
            f"n_Ne {10 ** des_ne[k]:.2e}")
        say(f"        there: P(Z <= 0) = {zok[k].mean():.3f}, P(tau too short) = {fast[k].mean():.3f}, "
            f"P(tau too long) = {slow[k].mean():.3f}")
        fails = {"runaway beam (Z > 0)": (~zok[k]).mean(), "quench too fast": (fast[k] & zok[k]).mean(),
                 "quench too slow": (slow[k] & zok[k]).mean()}
        say("        failures at the best design: " + ", ".join(f"{a} {b:.3f}" for a, b in fails.items()))
        say(f"        for comparison, best possible on ONE constraint alone: max P(Z <= 0) = {zok.mean(1).max():.3f}, "
            f"max P(tau in window) = {(~fast & ~slow).mean(1).max():.3f}")
        # value of information
        null = np.mean([info_value(succ, rng.integers(0, 9, args.samples)) - p_best for _ in range(5)])
        evpi = {g: info_value(succ, group_bins(u, keys)) - p_best for g, keys in groups.items()}
        res[sig] = dict(p_best=p_best, k=k, evpi=evpi, null=null, succ_mean=succ.mean(1),
                        zok=zok.mean(1), tauok=(~fast & ~slow).mean(1))

    say("\n[2] Best design at sigma = 0.35")
    pb = res[0.35]["p_best"]
    say(f"    max P_joint in the realistic region = {pb:.3f} -> "
        + ("no design reaches 95%" if pb < 0.95 else "a design reaches 95%"))

    say("\n[3] Value of information: gain in the best design's P_joint from knowing a group before choosing")
    say("    (raw estimate minus a null control with uninformative bins; null bias: "
        + ", ".join(f"sigma {s}: {res[s]['null']:+.3f}" for s in SIGMAS_MAIN) + ")")
    say(f"    {'group':32s}" + "".join(f"  sigma={s:<5}" for s in SIGMAS_MAIN))
    for g in groups:
        say(f"    {g:32s}" + "".join(f"  {res[s]['evpi'][g] - res[s]['null']:+10.3f}" for s in SIGMAS_MAIN))
    for s in SIGMAS_MAIN:
        top = max((g for g in groups if not g.startswith("(extra)")), key=lambda g: res[s]["evpi"][g])
        say(f"    sigma = {s}: most valuable single group = {top}")

    # ---- sigma* scan
    say("\n[4] How accurate must assimilation be? Best design's P_joint vs sigma")
    scan = []
    for sig in SIGMAS_SCAN:
        u = np.clip(rng.random((args.scan_samples, len(INPUT_ORDER_P2))), 1e-12, 1 - 1e-12)
        zok, fast, slow = evaluate(emu, des_nd, des_ne, from_unit_p2(u, sig))
        scan.append(best(zok & ~fast & ~slow)[0])
        say(f"    sigma = {sig:<5} (factor {np.exp(2 * sig):.2f} at 2 sigma): max P_joint = {scan[-1]:.3f}")
    scan = np.array(scan)
    above = np.flatnonzero(scan >= 0.95)
    if above.size == 0:
        say("    sigma*: no tested sigma reaches 95% -> even sigma = 0.1 is not enough in this model")
    elif above[-1] == len(scan) - 1 and above.size == len(scan):
        say("    sigma*: every tested sigma reaches 95%")
    else:
        i = np.flatnonzero(scan < 0.95)[0]
        s0, s1, p0, p1 = SIGMAS_SCAN[i - 1], SIGMAS_SCAN[i], scan[i - 1], scan[i]
        s_star = s0 + (p0 - 0.95) / (p0 - p1) * (s1 - s0) if i > 0 else np.nan
        say(f"    sigma* (best design first reaches 95%) ~ {s_star:.2f}, i.e. injected amounts within a factor "
            f"{np.exp(2 * s_star):.2f} at 2 sigma (interpolated)")

    # ---- Pusztai optimum
    say("\n[5] The Pusztai et al. 2023 optimum (n_D ~ 1e22, n_Ne ~ 3e18) under this criterion, sigma = 0.35")
    u = np.clip(rng.random((args.samples, len(INPUT_ORDER_P2))), 1e-12, 1 - 1e-12)
    zok, fast, slow = evaluate(emu, np.array([PUSZTAI_OPT[0]]), np.array([PUSZTAI_OPT[1]]), from_unit_p2(u, 0.35))
    say(f"    P(Z <= 0) = {zok.mean():.3f}, P(tau too short) = {fast.mean():.3f}, P(tau too long) = {slow.mean():.3f}, "
        f"P_joint = {(zok & ~fast & ~slow).mean():.3f}")
    nomz, nomf, noms = evaluate(emu, np.array([PUSZTAI_OPT[0]]), np.array([PUSZTAI_OPT[1]]), nom)
    tnom = float(emu.tau_at(PUSZTAI_OPT[0], PUSZTAI_OPT[1]))
    znom = float(emu.z(PUSZTAI_OPT[0], PUSZTAI_OPT[1], 1.0, 1.0, NOMINAL_P2["aw"], NOMINAL_P2["nt"], NOMINAL_P2["r"]))
    say(f"    at nominal inputs: Z = {znom:+.1f}, tau_CQ = {1e3 * tnom:.0f} ms, T_e = {float(emu.te_at(*PUSZTAI_OPT)):.1f} eV")

    # ---- 6. DESCRIPTIVE: how far apart are the two constraints?
    say("\n[6] DESCRIPTIVE: best design if the upper quench-time limit were relaxed (sigma = 0.35, lower limit 50 ms)")
    u = np.clip(rng.random((4000, len(INPUT_ORDER_P2))), 1e-12, 1 - 1e-12)
    x = from_unit_p2(u, 0.35)
    nd_off, ne_off = np.log10(x["aD"]), np.log10(x["aNe"])
    for tmax in [0.15, 0.3, 0.5, 1.0, 3.0, 10.0]:
        pmax, kbest = 0.0, 0
        for a in range(0, len(des_nd), 60):
            sl = slice(a, a + 60)
            ld = des_nd[sl, None] + nd_off[None, :]
            le = des_ne[sl, None] + ne_off[None, :]
            z = emu.z(ld, le, x["fpb"][None, :], x["fj"][None, :], x["aw"][None, :], x["nt"][None, :], x["r"][None, :])
            tau = emu.tau_at(ld, le, x["fpb"][None, :], x["aw"][None, :])
            p = ((z <= 0) & (tau >= TAU_WIN[0]) & (tau <= tmax)).mean(1)
            if p.max() > pmax:
                pmax, kbest = p.max(), a + int(np.argmax(p))
        say(f"    tau_CQ <= {1e3 * tmax:6.0f} ms: max P_joint = {pmax:.3f} at n_D {10 ** des_nd[kbest]:.2e}, "
            f"n_Ne {10 ** des_ne[kbest]:.2e}")

    # ---- full-map probabilities for the figure (sigma = 0.35)
    lnd_m = axis(*MAP_ND)
    MND, MNE = np.meshgrid(lnd_m, lne, indexing="ij")
    u = np.clip(rng.random((3000, len(INPUT_ORDER_P2))), 1e-12, 1 - 1e-12)
    zok, fast, slow = evaluate(emu, MND.ravel(), MNE.ravel(), from_unit_p2(u, 0.35))
    shp = MND.shape
    maps = dict(pz=zok.mean(1).reshape(shp), ptau=(~fast & ~slow).mean(1).reshape(shp),
                pj=(zok & ~fast & ~slow).mean(1).reshape(shp))
    np.savez(RESULTS / "p2_joint.npz", log_nd=lnd_m, log_nne=lne, sigmas=SIGMAS_SCAN, scan=scan,
             **{f"{k}_map": v for k, v in maps.items()},
             best=np.array([[s, res[s]["p_best"], des_nd[res[s]["k"]], des_ne[res[s]["k"]]] for s in SIGMAS_MAIN]))
    make_figure(lnd_m, lne, maps, res, des_nd, des_ne)
    say(f"\nSaved results/p2_joint.txt, .npz and figures/p2_joint.png ({(time.time() - t0) / 60:.1f} min)")
    (RESULTS / "p2_joint.txt").write_text("\n".join(out), encoding="utf-8")


def make_figure(lnd, lne, maps, res, des_nd, des_ne):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    titles = {"pz": "P(no runaway beam: Z <= 0)", "ptau": "P(quench time 50-150 ms)",
              "pj": "P(both) = P_joint"}
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharey=True, layout="constrained")
    for ax, key in zip(axes, ["pz", "ptau", "pj"]):
        pc = ax.pcolormesh(lnd, lne, maps[key].T, shading="auto", cmap="viridis", vmin=0, vmax=1)
        ax.contour(lnd, lne, maps[key].T, levels=[0.5, 0.95], colors=["w", "r"], linewidths=[0.8, 1.2])
        ax.axvspan(REGION_ND[0], REGION_ND[1], fill=False, edgecolor="w", ls="--", lw=1)
        ax.plot(*PUSZTAI_OPT, "x", color="m", ms=9, mew=2, label="Pusztai 2023 optimum")
        k = res[0.35]["k"]
        ax.plot(des_nd[k], des_ne[k], "*", color="orange", ms=13, mec="k", label="best design (sigma 0.35)")
        ax.set_title(titles[key] + "  (sigma = 0.35)", fontsize=10)
        ax.set_xlabel("log10 n_D injected [m^-3]")
    axes[0].set_ylabel("log10 n_Ne injected [m^-3]")
    axes[0].legend(fontsize=7, loc="upper left")
    fig.colorbar(pc, ax=axes, label="probability (white: 50%, red: 95%); dashed box = design region")
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "p2_joint.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
