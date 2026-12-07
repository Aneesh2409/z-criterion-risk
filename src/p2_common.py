"""
Phase 2 shared helpers.

Segment classification rule (cliff / smooth / wall).
For each n_D column where the nominal Z = 0 line crosses inside the map, take the
nominal T_e in the grid cells just below (T_lo, the safe side) and just above
(T_hi, the unsafe side) the crossing:
    wall   : T_hi < 3 eV
    cliff  : T_lo / T_hi >= 3      (a temperature jump across the line)
    smooth : everything else
Columns where the line does not cross inside the map are labelled 'none'.
"""

import numpy as np

WALL_TE = 3.0      # eV
CLIFF_RATIO = 3.0


def classify_segments(emu, lnd, lne, z_nom):
    """Return (labels, crossing log10 n_Ne, T_lo, T_hi) per n_D column."""
    te = emu.te_at(lnd[None, :], lne[:, None])          # (n_ne, n_nd)
    labels, line, t_lo, t_hi = [], [], [], []
    for j in range(len(lnd)):
        col = z_nom[:, j]
        idx = np.flatnonzero(col >= 0.0)
        if col[0] >= 0.0 or idx.size == 0:
            labels.append("none"); line.append(np.nan); t_lo.append(np.nan); t_hi.append(np.nan)
            continue
        i = idx[0]
        lo, hi = te[i - 1, j], te[i, j]
        a, b = col[i - 1], col[i]
        f = -a / (b - a) if b != a else 0.0
        line.append(lne[i - 1] + f * (lne[i] - lne[i - 1]))
        t_lo.append(lo); t_hi.append(hi)
        if hi < WALL_TE:
            labels.append("wall")
        elif lo / hi >= CLIFF_RATIO:
            labels.append("cliff")
        else:
            labels.append("smooth")
    return np.array(labels), np.array(line), np.array(t_lo), np.array(t_hi)


def print_segments(lnd, labels, line, t_lo, t_hi, say=print):
    say(f"    {'n_D':>9s}  {'segment':7s}  {'n_Ne on line':>12s}  {'T_e safe side':>13s}  {'T_e unsafe side':>15s}")
    for j in range(len(lnd)):
        if labels[j] == "none":
            continue
        say(f"    {10 ** lnd[j]:9.2e}  {labels[j]:7s}  {10 ** line[j]:12.2e}  {t_lo[j]:11.1f} eV  {t_hi[j]:13.1f} eV")
    for s in ("cliff", "smooth", "wall"):
        m = labels == s
        if m.any():
            say(f"    {s:7s}: {m.sum():2d} columns, n_D {10 ** lnd[m].min():.1e} to {10 ** lnd[m].max():.1e}")
