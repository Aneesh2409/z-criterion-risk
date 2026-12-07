"""
PHASE 2, step P2.6 (part 1): extract the reference curves from Zaar et al. Fig. 5a (ITER, 1D).

From the paper's PDF (page 17, panel a):
  - the filled contours are an embedded image with discrete colours; the 1D DREAM
    "runaway conversion >= 1%" boundary is the edge of the black (< 0.01) region:
    for each n_D pixel column, the lowest n_Ne pixel that is not black;
  - the analytical (green) and semi-analytical (grey) Z = 0 lines and the orange dashed
    50 eV isotherm are vector paths, read directly.
Axes: the image spans exactly n_D 1e20-1e22 and n_Ne 1e16-1e20 (checked against the
tick-label positions, printed below). Everything is resampled to our 0.05-dec n_D grid.

Run from the project root (needs: pip install pymupdf):
  python src/p2_extract_fig5.py --pdf "path/to/the/paper.pdf"
Writes results/fig5a_reference.npz and figures/p2_fig5a_extraction.png (overlay check).
"""

import argparse
from pathlib import Path

import numpy as np

RESULTS, FIGURES = Path("results"), Path("figures")
X_RANGE, Y_RANGE = (20.0, 22.0), (16.0, 20.0)       # log10 n_D, log10 n_Ne of panel (a)
GRID_ND = np.round(np.arange(20.0, 22.0 + 1e-9, 0.05), 6)
BLACK = np.array([1, 1, 4])                          # colour of the "< 0.01" band
STYLES = {"green": (0.173, 0.627, 0.173), "grey": (0.75, 0.75, 0.75), "orange": (1.0, 0.498, 0.055)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    args = ap.parse_args()
    import pymupdf

    doc = pymupdf.open(args.pdf)
    page = next(p for p in doc if "radial proﬁles (ﬁlled contours)" in p.get_text()
                or "radial profiles (filled contours)" in p.get_text())
    imgs = sorted(page.get_image_info(xrefs=True), key=lambda i: i["bbox"][0])
    imgs = [i for i in imgs if i["width"] > 100]
    ia = imgs[0]                                      # panel (a) is the left one
    x0, y0, x1, y1 = ia["bbox"]
    print(f"Fig. 5 found on PDF page {page.number + 1}; panel (a) image {ia['width']}x{ia['height']} px "
          f"at page coords x {x0:.1f}-{x1:.1f}, y {y0:.1f}-{y1:.1f}")

    # axis check from tick labels: '1020' / '1022' on x, '1016' / '1020' on y (left panel)
    spans = [(l["bbox"], "".join(s["text"] for s in l["spans"])) for b in page.get_text("dict")["blocks"]
             for l in b.get("lines", [])]
    xt = {t: (bb[0] + bb[2]) / 2 for bb, t in spans if t in ("1020", "1022") and bb[0] < x1 and bb[1] > y1}
    yt = {t: (bb[1] + bb[3]) / 2 for bb, t in spans if t in ("1016", "1020") and bb[2] < x0}
    print(f"Axis check: x tick 1e20 at {xt.get('1020', np.nan):.1f} (image left {x0:.1f}), "
          f"1e22 at {xt.get('1022', np.nan):.1f} (image right {x1:.1f}); "
          f"y tick 1e16 at {yt.get('1016', np.nan):.1f} (image bottom {y1:.1f}), "
          f"1e20 at {yt.get('1020', np.nan):.1f} (image top {y0:.1f})")

    pix = pymupdf.Pixmap(doc, ia["xref"])
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[..., :3]
    h, w, _ = img.shape
    black = np.all(np.abs(img.astype(int) - BLACK) <= 6, axis=2)
    col_ld = X_RANGE[0] + (X_RANGE[1] - X_RANGE[0]) * (np.arange(w) + 0.5) / w
    row_le = Y_RANGE[1] - (Y_RANGE[1] - Y_RANGE[0]) * (np.arange(h) + 0.5) / h
    ref_px = np.full(w, np.nan)       # lowest non-black n_Ne per pixel column
    for c in range(w):
        nb = np.flatnonzero(~black[:, c])                    # rows (top = 0) that are not black
        if nb.size == 0:
            continue                                         # whole column < 1%: no boundary
        ref_px[c] = row_le[nb.max()]                         # lowest such pixel on the plot

    def to_data(pt):
        return (X_RANGE[0] + (pt.x - x0) / (x1 - x0) * (X_RANGE[1] - X_RANGE[0]),
                Y_RANGE[1] - (pt.y - y0) / (y1 - y0) * (Y_RANGE[1] - Y_RANGE[0]))

    lines = {}
    for dr in page.get_drawings():
        col = dr.get("color")
        r = dr["rect"]
        inside = x0 - 2 <= r.x0 and r.x1 <= x1 + 2 and y0 - 2 <= r.y0 and r.y1 <= y1 + 2   # skips the legend
        if col is None or not inside:
            continue
        for name, rgb in STYLES.items():
            if np.allclose(col, rgb, atol=0.02) and (dr.get("width") or 0) > 1.0:
                segs = [(to_data(it[1]), to_data(it[-1])) for it in dr["items"]]   # line segments (start, end)
                lines.setdefault(name, []).extend(segs)
    print("Vector curves found: " + ", ".join(f"{k} ({len(v)} segments)" for k, v in lines.items()))

    half = 0.025
    ref = np.full(len(GRID_ND), np.nan)
    for j, ld in enumerate(GRID_ND):
        m = (col_ld >= ld - half) & (col_ld < ld + half)
        v = ref_px[m]
        if m.any() and np.isfinite(v).all():
            ref[j] = np.median(v)
    vec = {}
    for name, segs in lines.items():
        out = np.full(len(GRID_ND), np.nan)
        for j, ld in enumerate(GRID_ND):
            ys = []
            for (xa, ya), (xb, yb) in segs:          # every segment that crosses this n_D
                if min(xa, xb) - 1e-9 <= ld <= max(xa, xb) + 1e-9:
                    ys.append(ya if xa == xb else ya + (ld - xa) / (xb - xa) * (yb - ya))
            if ys:
                out[j] = min(ys)                      # lowest crossing, like our own lines
        vec[name] = out

    RESULTS.mkdir(exist_ok=True)
    np.savez(RESULTS / "fig5a_reference.npz", log_nd=GRID_ND, ref_1pct=ref, z0_analytical=vec.get("green"),
             z0_semi=vec.get("grey"), te50=vec.get("orange"), ref_px=ref_px, col_ld=col_ld)
    print(f"\n{'n_D':>9s}  {'1D DREAM 1% edge':>16s}  {'their Z=0 (analyt.)':>19s}  {'their Z=0 (semi)':>16s}  {'their 50 eV':>11s}")
    for j in range(0, len(GRID_ND), 2):
        f = [ref[j], vec.get("green", ref * np.nan)[j], vec.get("grey", ref * np.nan)[j], vec.get("orange", ref * np.nan)[j]]
        say = "  ".join(f"{(10 ** v if np.isfinite(v) else np.nan):>14.2e}" for v in f)
        print(f"{10 ** GRID_ND[j]:9.2e}  {say}")
    make_figure(img, lines, GRID_ND, ref)
    print(f"\nSaved {RESULTS / 'fig5a_reference.npz'} and {FIGURES / 'p2_fig5a_extraction.png'}")


def make_figure(img, lines, grid, ref):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(img, extent=[*X_RANGE, *Y_RANGE], aspect="auto")
    ax.plot(grid, ref, "o", ms=4, mfc="none", mec="cyan", mew=1.5, label="extracted 1D DREAM 1% edge")
    sty = {"green": ("g", "-"), "grey": ("0.6", "-"), "orange": ("orange", "--")}
    for name, segs in lines.items():
        for k, ((xa, ya), (xb, yb)) in enumerate(segs):
            ax.plot([xa, xb], [ya, yb], sty[name][1], color=sty[name][0], lw=1.2,
                    label=None if k else {"green": "their Z = 0 (analytical)", "grey": "their Z = 0 (semi-analytical)",
                           "orange": "their 50 eV isotherm"}[name])
    ax.set_xlabel("log10 n_D [m^-3]")
    ax.set_ylabel("log10 n_Ne [m^-3]")
    ax.set_title("Extraction check: Zaar et al. Fig. 5a with extracted curves on top")
    ax.legend(fontsize=7, loc="upper left")
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "p2_fig5a_extraction.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
