"""
Check on the 'margin >= 2x' fraction reported by risk_mc.py: how much of it
comes from columns where the P = 5% contour runs off the bottom of the
map (near the recombination wall)? Those margins are really the wall shift seen
from the side, so this reports the fraction with and without them.

Reads results/risk_maps.npz written by risk_mc.py. Run from the project root:
  python src/margin_edges.py              # main run
  python src/margin_edges.py sig020      # a tagged sensitivity run
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from risk_mc import LOG2, lowest_crossing  # noqa: E402

tag = f"_{sys.argv[1]}" if len(sys.argv) > 1 else ""
p = np.load(Path("results") / f"risk_maps{tag}.npz")
lnd, lne, z_nom = p["log_nd"], p["log_nne"], p["z_nominal"]
nom, nom_code = lowest_crossing(z_nom, lne, 0.0)
horiz = nom_code == 0
print(f"{horiz.sum()} of {len(lnd)} n_D columns have the nominal Z=0 line inside the map "
      f"(n_D {10 ** lnd[horiz].min():.1e} to {10 ** lnd[horiz].max():.1e})\n")

print(f"{'scenario':22s} {'frac>=2x':>9s} {'edge cols':>10s} {'frac>=2x, edge cols dropped':>28s}")
for key in [k for k in p.files if k not in ("log_nd", "log_nne", "z_nominal")]:
    p5, p5_code = lowest_crossing(p[key], lne, 0.05)
    m = nom - p5
    big = np.abs(m) >= LOG2 - 1e-12
    edge = horiz & (p5_code != 0)
    keep = horiz & ~edge
    f_all = big[horiz].mean()
    f_keep = big[keep].mean() if keep.any() else np.nan
    print(f"{key:22s} {f_all:9.2f} {edge.sum():10d} {f_keep:28.2f}")
