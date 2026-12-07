# A probabilistic analysis of the factors controlling the 𝒵-criterion boundary in ITER.

## Set-up and definitions

**Scope.** This study propagates input uncertainty through the authors’ public `Zcriterion` package ([https://github.com/chalmersplasmatheory/Zcriterion](https://github.com/chalmersplasmatheory/Zcriterion), commit `84bc3a6`) for the ITER DT set-up of Fig. 3a of Zaar *et al.* (2026), and asks which inputs move the $\mathcal{Z} = 0$ boundary and by how much. All probabilities quoted are frequencies under the priors listed in the table of uncertain inputs, within the reduced (0D) model; they are not estimates of real-world probability.

**Nominal set-up.** $I_{p0} = 15\ \mathrm{MA}$, $R = 6.2\ \mathrm{m}$, $a = 2.0\ \mathrm{m}$, $a_\mathrm{wall} = 2.833\ \mathrm{m}$; background $n_\mathrm{D} = n_\mathrm{T} = 5\times10^{19}\ \mathrm{m^{-3}}$; photon flux $10^{18}\ \mathrm{m^{-2}\ s^{-1}}$ reduced by $10^3$; analytical $\mathcal{Z}$. The map spans injected $n_\mathrm{D} = 10^{20}\text{–}10^{22}$ and $n_\mathrm{Ne} = 10^{16}\text{–}10^{20}\ \mathrm{m^{-3}}$. Unless stated otherwise, both current-density factors (defined below) equal 1, as in Fig. 3a.

**Definitions.**

**Criterion and boundary.** $\mathcal{Z} = N_\mathrm{ava} + \ln n_\mathrm{seed}$ in the paper’s normalisation. $\mathcal{Z} > 0$ indicates significant runaway generation ($\mathcal{Z} = 0$ corresponds to roughly 1% conversion, about 150 kA in ITER). The boundary is the $\mathcal{Z} = 0$ line in the $(n_\mathrm{D}, n_\mathrm{Ne})$ plane, designs below it (less neon) are on the safe side.

**Decades and shifts.** Distances in density are given in decades (dec), i.e. powers of ten (0.3 dec ≈ a factor of 2). A shift of the boundary is measured in $n_\mathrm{Ne}$ at fixed $n_\mathrm{D}$. A column is one $n_\mathrm{D}$ value on the 0.05-dec grid.

**Two current densities.** The criterion uses the pre-disruption current density in two places: in the runaway dynamics (through $E_1 = j_0/(\sigma E_c)$, which sets the seeds and the avalanche) and in the ohmic heating term $j^2/\sigma$ of the power balance. I scale them separately, as $f_j = j/\langle j\rangle$ and $f_\mathrm{PB} = j_\mathrm{PB}/\langle j\rangle$. Fig. 3a corresponds to $f_j = f_\mathrm{PB} = 1$. The cautious choice of Sec. 5.1 uses the on-axis value $f_j \approx 1.41$ in the runaway dynamics and keeps the average in the power balance ($f_\mathrm{PB} = 1$). The tied variant sets $f_\mathrm{PB} = f_j$.

**Hot and cold solutions, root choice.** The post-injection temperature $T_e$ is where ohmic heating balances radiation. In part of the map this balance has two stable solutions, a hot one (hundreds of eV) and a cold one (around 30 eV). The package takes the coldest stable solution, that being the root choice.

**Cliff and smooth segments.** For each column I compare $T_e$ just on the safe side of the nominal $\mathcal{Z} = 0$ line with $T_e$ just on the unsafe side. The column belongs to the cliff if the ratio is at least 3, and to the smooth segment otherwise. On the cliff, crossing the line means dropping from the hot to the cold solution; on the smooth segment the plasma is cold on both sides. The extent of the cliff depends on $f_j$, ending at $n_\mathrm{D} = 5.6\times10^{20}$ for $f_j = 1.0$ and at $1.41\times10^{21}$ for $f_j = 1.4$. The latter coincides with the paper’s statement (Sec. 5.1) that $\mathcal{Z} = 0$ follows the 50 eV isotherm up to $n_\mathrm{D} \approx 1.5\times10^{21}$. I use only the rule above throughout, $f_j$ is always stated.

**Total-effect Sobol index.** For an output $Y$ and an input (or group of inputs) $X_i$,

```math
S_{T,i} = \frac{\mathrm{E}\left[\mathrm{Var}(Y \mid X_{\sim i})\right]}{\mathrm{Var}(Y)},
```

the fraction of the variance of $Y$ that remains, on average, when every input except $X_i$ is fixed. It counts $X_i$’s interactions with other inputs, so indices can sum to more than 1, and a sum well above 1 signals strong interaction. Indices are estimated with the Jansen estimator ($N = 8192$) at each point of the nominal boundary and reported as the median over the columns of a segment.

**Breach indicator.** $\mathbf{1}[\mathcal{Z} > 0]$, its mean over draws is the breach probability, and its Sobol indices show which inputs decide whether a design changes side. These indicator indices are exploratory.

**Uncertain Inputs and Evaluation.**

| Input | Prior | Basis |
|---|---|---|
| U1: photon-flux reduction | log-uniform $10^3\text{–}10^4$ | Sec. 4.2 (“three to four orders”) |
| U2: current density for runaway dynamics, $f_j = j/\langle j\rangle$ | uniform 1.0–1.4 | Sec. 5.1 (on-axis ≈ 1.4×) |
| U3: effective wall radius | uniform 2.65–3.00 m | assumed |
| U4: tritium density | uniform $3\times10^{19}\text{–}7\times10^{19}\ \mathrm{m^{-3}}$ | assumed |
| U5: assimilated fraction, D and Ne separately | lognormal, median 1, $\sigma_\mathrm{ln} = 0.35$ | assumed; also run at 0.2 and 0.5 |
| U6: current density in the power balance, $f_\mathrm{PB}$ | uniform 0.7–1.4 | Sec. 5.1 discussion; lower end assumed; also run at 0.8–1.4 |

$\mathcal{Z}$ is evaluated from tables of package outputs (0.05-decade density grid, 8 levels of $f_\mathrm{PB}$, 9 of $f_j$) combined with the criterion’s exact scalings in $a_\mathrm{wall}$, $n_\mathrm{T}$ and photon flux. Against direct package calls at 60 random points near the boundary, this agrees in sign at 60/60 points (median $|\Delta\mathcal{Z}| = 0.009$). Attribution uses grouped Sobol indices (Saltelli first-order, Jansen total-effect, $N = 8192$). These are computed of $\mathcal{Z}$ clipped to $[-40, 60]$ and of the breach indicator $\mathbf{1}[\mathcal{Z} > 0]$.

## Summary

I propagated input uncertainty through the public `Zcriterion` package (Zaar, Pusztai, Ekmark & Fülöp 2026; ITER DT set-up of their Fig. 3a) to ask which uncertainties actually move the $\mathcal{Z} = 0$ boundary. The analysis turned out the following results

1. **Reproduction:** Fig. 3a, Fig. 1a and the Fig. 5a criterion line were all reproduced to confirm a consistent baseline. Fig. 3a and Fig. 1a match by eye, and the Fig. 5a criterion line reproduces to a median of 0.026 dec in $n_\mathrm{Ne}$ (max 0.059). One discrepancy remains, my tritium-only contour rises more steeply with $n_\mathrm{D}$ than the one in Fig. 3a, and I have not found the cause. The small effect of tritium density in point 3 is therefore a property of the released package, not checked against the paper’s tritium calculation.
2. **Root choice.** On the cliff, the power balance has both a hot and a cold stable solution across a band about 1 dec wide in $n_\mathrm{Ne}$. Taking the hottest stable solution instead of the coldest moves the $\mathcal{Z} = 0$ line up by 0.93–1.17 dec (median 1.06) at $f_j = 1.0$. This is larger than the 0.60–0.65 dec shift from moving the heating current across its whole prior range ($f_\mathrm{PB} = 0.7\text{–}1.4$).
3. **Quantifying what moves the boundary under uncertainty:**
   - On the cliff segment, assimilation uncertainty and the heating current density control it together, with their median total effect indices of 0.57 and 0.62, since these sum to more than 1, the two interact strongly. Priors determine which one of these factors leads, U6 at $\sigma_\mathrm{ln} = 0.2$ (0.82 vs 0.31), U5 at $\sigma_\mathrm{ln} = 0.5$ (0.73 vs 0.46) and U5 again when the U6 range is narrowed to 0.8–1.4 (0.68 vs 0.52). The runaway current density (U2) contributes 0.03.
   - On the smooth segment the same 2 inputs lead (U5 0.56, U6 0.47), and U2 rises to 0.13
   - Flux, Tritium and wall radius have total-effect indices of $\mathcal{Z}$ of at most 0.13 in all runs. However, for the breach indicator the wall radius reaches 0.22 − 0.29, the changes in $\mathcal{Z}$ thus created are enough to flip the sign near the line.
   - The seeds barely move the cliff (median 0.004 dec per decade of photon flux) and move the smooth segment weakly (median 0.19 dec per decade).
4. **Comparison with the 1D DREAM result.** I extracted the 1D DREAM boundary from Fig. 5a and compared it with the 0D line under each choice of current densities. Over the full $n_\mathrm{D}$ range the Sec. 5.1 choice is closest (RMS 0.25 dec, against 0.46 for $f_j = f_\mathrm{PB} = 1$ and 0.29 for the tied variant); restricted to $n_\mathrm{D} \le 2\times10^{21}$ the tied variant does better (0.14 vs 0.23). On the cliff the 1D edge lies 0.13–0.40 dec above the Sec. 5.1 line, inside the band where both solutions exist and nearer its cold edge, so the 0D criterion is conservative there. No single constant heating current reproduces the 1D edge: the $f_\mathrm{PB}$ that would put the 0D line on it ranges from 1.16 to 1.58 along the cliff (median 1.28).

## Uncertainty effects on each part of the boundary

On the cliff the line sits where the cold solution first appears, which is set by the power balance (Sec. 5.1), so assimilation (U5) and the heating current density (U6) dominate. Moving $f_\mathrm{PB}$ from 0.7 to 1.4 lifts the cliff line by 0.60 − 0.65 dec in every cliff column, close to $\log_{10} 2^2 = 0.60$, as expected from the $j^2/\sigma$ heating term in eq. (3.14). Because $\mathcal{Z}$ jumps across the cliff (median jump 28), it responds to U5 and U6 almost as a step, and a step is not additive in its inputs. This is why their total-effect indices sum to more than 1.

| Run | Cliff U5 | Cliff U6 | Cliff U2 | Smooth U5 | Smooth U6 | Smooth U2 |
|---|---|---|---|---|---|---|
| $\sigma = 0.35$ (nominal) | 0.57 | 0.62 | 0.03 | 0.56 | 0.47 | 0.13 |
| $\sigma = 0.2$ | 0.31 | 0.82 | 0.03 | 0.32 | 0.56 | 0.23 |
| $\sigma = 0.5$ | 0.73 | 0.46 | 0.03 | 0.69 | 0.39 | 0.08 |
| $\sigma = 0.35$, $f_\mathrm{PB}$ 0.8-1.4 | 0.68 | 0.52 | 0.03 | 0.63 | 0.41 | 0.13 |

Total-effect indices of $\mathcal{Z}$, medians over the columns of each segment, $f_j = 1.0$.

Which of U5 and U6 leads depends on the widths of their priors, so I read nothing into the ranking. For $\mathcal{Z}$, U1, U3 and U4 stay below 0.14 in every column of every run, the largest being U3 in the middle of the smooth segment. U2 matters only on part of the smooth segment ($n_\mathrm{D} \approx 1.3\times10^{21} - 3.5\times10^{21}$) and only for $\sigma \le 0.35$, where it reaches $S_T \approx 0.37$ (0.53 at $\sigma = 0.2$). The breach-indicator indices, which are exploratory, differ in places. On the smooth segment U3 reaches a median of about 0.25 and U1 about 0.1, and U2 has the largest index beyond $n_\mathrm{D} \approx 1.6 - 1.8\times10^{21}$ in three of the four runs.

Sec. 4.2 notes that the seeds enter $\mathcal{Z}$ only through their logarithm, so a decade of photon flux shifts $\mathcal{Z}$ by $\ln 10 \approx 2.3$. How far that moves the line depends on the segment. Across a photon-flux sweep (reduction $10^2\text{–}10^5$) the cliff line moves by a median of 0.004 dec per decade of flux, since the jump in $\mathcal{Z}$ across the cliff is far larger than 2.3. The exception is the last cliff columns before the smooth segment ($n_\mathrm{D} = 4.5\times10^{20} - 5.6\times10^{20}$), which move by up to 0.074 dec per decade. On the smooth segment, where $\mathcal{Z}$ varies gradually, the line moves by a median of 0.19 dec per decade.

**Tied current densities.** Setting $f_\mathrm{PB} = f_j$ lifts the line relative to the Sec. 5.1 choice, by 0.29 dec on the cliff (the $j^2$ law again, $\log_{10} 1.4^2$) and by 0.30 − 0.75 dec on the smooth segment, so the Sec. 5.1 combination is the more cautious, as Sec. 5.1 states. With the tied input, its total-effect index falls to 0.27 (cliff) and 0.21 (smooth) and U5 rises to 0.92. On the cliff the fall comes from the narrower range of $j^2$ (a factor of 1.96 rather than 4), not from cancellation; only on the smooth segment do the two effects of the current partly offset.

![Figure 1](figures/p2_attribution.png)

**Figure 1:** Top: the nominal $\mathcal{Z} = 0$ line on the $T_e$ map, each column coloured by the input with the largest total-effect index (circles: cliff columns, squares: smooth). Bottom: total-effect indices of $\mathcal{Z}$ along the boundary. $\sigma = 0.35$, $f_j = 1.0$. Indices are point estimates ($N = 8192$) without confidence intervals; where U5 and U6 differ by less than about 0.06, the colouring should not be read as a ranking.

## Root choice

Where the power balance has two stable solutions, the package takes the coldest. The paper’s reasoning is that the thermal quench drops the plasma to a few eV, after which ohmic heating raises the temperature from below until it reaches the first stable solution. Recomputing the nominal map with the hottest stable solution instead gives the following.

- At $f_j = 1.0$, the $\mathcal{Z} = 0$ line on the cliff moves up by 0.93 − 1.17 dec in $n_\mathrm{Ne}$ (median 1.06), the full width of the bistable band. The cold-solution line sits at the band’s lower edge, where the cold solution appears; the hot solution has $\mathcal{Z} < 0$ wherever it exists, so the hot-solution line sits at the upper edge, where the hot solution disappears.
- The band narrows towards the smooth segment and plays no role for $n_\mathrm{D} \ge 1.6\times10^{21}$ ($f_j = 1.0$) or $n_\mathrm{D} \ge 2.2\times10^{21}$ ($f_j = 1.4$).
- At $f_j = 1.4$ and $n_\mathrm{D} \le 1.4\times10^{20}$ the hot solution itself reaches $\mathcal{Z} > 0$ near the top of the band, so there the shift is smaller than the band width.

This shift is larger than the one from moving the heating current across its whole prior range (0.60 − 0.65 dec, see [Uncertainty effects on each part of the boundary](#uncertainty-effects-on-each-part-of-the-boundary)). The 1D DREAM boundary of Fig. 5a lies inside the band, nearer the cold-solution line (see [Against the 1D DREAM runs of Fig. 5a](#against-the-1d-dream-runs-of-fig-5a)), which supports the package’s choice.

![Figure 2](figures/p2_branch.png)

**Figure 2:** $T_e$ (coldest solution) with the bistable band hatched; $\mathcal{Z} = 0$ for the coldest (package) and hottest stable solutions, at $f_j = 1.0$ and 1.4.

## Against the 1D DREAM runs of Fig. 5a

The Sec. 5.1 choice is cautious at low $n_\mathrm{D}$, accurate around $1.5\text{–}2\times10^{21}$, and blind beyond $\approx 2.5\times10^{21}$, where the 1D runs show off-axis beams. I took the 1D “1% conversion” edge from the contour image embedded in the paper’s PDF, and the plotted $\mathcal{Z} = 0$ line from its vector paths. Our Sec. 5.1 line matches the plotted one to a median 0.026 dec (max 0.059).

| $n_\mathrm{D}$ range | Sec. 5.1 line minus 1D edge (dec in $n_\mathrm{Ne}$) |
|---|---|
| $10^{20}\text{–}1.3\times10^{21}$ (cliff) | −0.40 to −0.13 (1D tolerates 1.35–2.5× more neon) |
| $1.6\times10^{21}\text{–}2\times10^{21}$ | −0.12 to +0.05 |
| $2.5\times10^{21}$ and $3.2\times10^{21}$ | +0.25 and +0.57 |
| $> 3.2\times10^{21}$ | 1D shows ≥ 1% conversion down to $n_\mathrm{Ne} = 10^{16}$ |

Varying only $f_j$ (1.0–1.4) and $f_\mathrm{PB}$ (0.7–1.4), the 1D edge lies inside the 5–95% band of $P(\mathcal{Z} > 0)$ in 22 of 31 columns. The misses are at the lowest $n_\mathrm{D}$ (1D more lenient than $f_\mathrm{PB} = 1.4$ allows) and beyond $2.5\times10^{21}$, where no single 0D value can represent an edge-localised beam.

For $n_\mathrm{D} \le 2\times10^{21}$, the RMS mismatch is:

| Heating / runaway current | RMS (dec) |
|---|---|
| average / average (Fig. 3a) | 0.28 |
| average / on-axis (Sec. 5.1) | 0.23 |
| on-axis / on-axis | 0.14 |
| best fit: 1.25× / 1.40× (upper limit of my grid) | 0.11 |

Near-best pairs span heating 1.15 − 1.35× and runaways 1.30 − 1.40×. These are effective values that absorb every other 0D-vs-1D difference, not physical current densities.

Inverting the $j_\mathrm{PB}^2$ law column by column on the cliff gives an effective heating current that falls steadily from 1.58× average at $n_\mathrm{D} = 10^{20}$ to 1.16× at $1.26\times10^{21}$. One reading is that the radius at which the plasma collapse is decided moves outward as deuterium is added, ending in the off-axis regime at high $n_\mathrm{D}$. I offer that as a question, not a result.

![Figure 3](figures/p2_calibrate.png)

**Figure 3:** The 1D DREAM 1% conversion edge extracted from Fig. 5a (dots) against the criterion’s $\mathcal{Z} = 0$ line for three choices of the two current densities, and the band spanned by $f_j \in [1.0, 1.4]$, $f_\mathrm{PB} \in [0.7, 1.4]$ ($P(\mathcal{Z} > 0)$ from 5% to 95%).

## Robustness within the current-quench window

Requiring both $\mathcal{Z} \le 0$ and a current-quench time of 50–150 ms (the ITER window used by Pusztai *et al.* 2023), with $\tau_\mathrm{CQ}$ from the package, no injection in $n_\mathrm{D} = 10^{21} - 10^{22}$ is robust. At nominal inputs only 1.1% of that region passes both conditions. Under uncertainty the best design ($n_\mathrm{D} \approx 6.3\times10^{21}$, just before the recombination wall) passes in 11%, 7% and 4% of draws for $\sigma = 0.2$, 0.35 and 0.5, and in 12% even at $\sigma = 0.1$. The two conditions drag towards different temperatures, runaway safety needs $T_e$ high enough for a weak $E_1$, while the quench window needs a cooler, more resistive plasma. Relaxing the upper quench limit to 0.3, 1, 3 and 10 s raises the best design to 36%, 71%, 86% and 98%. $\tau_\mathrm{CQ}$ here is the 0D cylindrical estimate at fixed temperature, so the size of the gap is indicative only. Its direction is consistent with the view that injection tuning alone cannot avoid runaways in activated ITER plasmas without additional losses such as scrape-off.

![Figure 4](figures/p2_joint.png)

**Figure 4:** $\sigma = 0.35$: probability of $\mathcal{Z} \le 0$ (left), of a 50–150 ms current quench (middle), and of both (right). The dashed box marks $n_\mathrm{D} = 10^{21}\text{–}10^{22}$.

## Limitations

- **Model scope.** Everything is computed using the model’s 0D scope. Scrape-off, hot tail and Dreicer seeds are not accounted for. Furthermore, a fixed temperature is assumed and no time evolution is incorporated.
- **Assumed priors.** U3–U6 are my assumptions. I ran sensitivity runs for U5 and U6, and the rankings that depend on them are flagged as prior-dependent above.
- **Analytical form only.** I used the analytical $\mathcal{Z}$ throughout; the semi-analytical form is not in the uncertainty band.
- **Extraction error.** The 1D edge was extracted from a raster image, so treat values within about ±0.03 dec as indistinguishable.
- **Quench time.** $\tau_\mathrm{CQ}$ is the package’s cylindrical estimate and is used for ordering, not absolute timing.

## Reproducing the results

**Set-up.** From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` installs Zaar *et al.*’s `Zcriterion` package directly from its GitHub repository, pinned to commit `84bc3a6`, the version used for every result here. The package is not copied into this repository.

**Results without rerunning.** Every number in this README is printed in the text files in `results/`, and every figure is in `figures/`. The tables of package outputs that the analysis runs on are included (`results/tables.npz`, `results/tables_u6.npz`), so the analysis scripts can be rerun without rebuilding them.

**Scripts.** All scripts are run from the repository root and write to `results/` and `figures/`.

| Command | Output | Used in |
|---|---|---|
| `python src/validate_fig3a.py` | `figures/fig1a_Te.png`, `figures/fig3a_Z.png` | Summary, point 1 |
| `python src/build_tables.py`<br>`python src/build_tables_u6.py` | `results/tables.npz`, `results/tables_u6.npz` | all steps below (slow; both tables are included) |
| `python src/p2_check_u6.py` | `results/p2_check_u6.txt` | Uncertain Inputs and Evaluation (60/60 sign check); Uncertainty effects ($f_\mathrm{PB}$ shift) |
| `python src/p2_attribution.py`<br>`python src/p2_attribution.py --sigma-assim 0.2 --tag sig020`<br>`python src/p2_attribution.py --sigma-assim 0.5 --tag sig050`<br>`python src/p2_attribution.py --fpb-range 0.8 1.4 --tag fpb08` | `results/p2_attribution*.txt`, `figures/p2_attribution*.png` | Summary, point 3; Uncertainty effects; Figure 1 |
| `python src/p2_seed_sweep.py`<br>`python src/p2_seed_sweep.py --fj 1.4` | `results/p2_seed_sweep*.txt`, `figures/p2_seed_sweep*.png` | Uncertainty effects (seeds); cliff and smooth segments |
| `python src/p2_branch.py` | `results/p2_branch.txt`, `figures/p2_branch.png` | Summary, point 2; Root choice; Figure 2 |
| `python src/p2_extract_fig5.py --pdf "path/to/paper.pdf"` | `results/fig5a_reference.npz` | 1D DREAM comparison (optional, see below) |
| `python src/p2_calibrate.py` | `results/p2_calibrate.txt`, `figures/p2_calibrate.png` | Summary, points 1 and 4; 1D DREAM comparison; Figure 3 |
| `python src/p2_joint.py` | `results/p2_joint.txt`, `figures/p2_joint.png` | Robustness; Figure 4 |

`src/p2_extract_fig5.py` reads Fig. 5a from your own copy of the paper’s PDF and needs `pip install pymupdf`. Its output, `results/fig5a_reference.npz`, is included, so this step can be skipped. It also writes an overlay check (`figures/p2_fig5a_extraction.png`) that contains the paper’s figure, so that image is not included here.

An earlier five-input version of the analysis (U1–U5, without U6) is in `src/risk_mc.py`, with outputs in `results/risk_summary*.txt`, `figures/risk_*.png`, `figures/sobol.png` and `figures/sig020/`, `figures/sig050/` (run with `--sigma-assim 0.2 --tag sig020` and `--sigma-assim 0.5 --tag sig050`). `src/margin_edges.py` is a check on its margin statistic. The other scripts reuse its emulator and helper functions.

## Repository layout

```
src/               analysis scripts (run from the repository root)
  zrisk_core.py    ITER set-up of Fig. 3a and calls into the Zcriterion package
  risk_mc.py       emulator, Monte Carlo and Sobol helpers (five-input version)
  p2_emulator.py   emulator and priors with all six inputs (U1–U6)
  p2_common.py     cliff / smooth segment classification
  ...              the scripts listed under Reproducing the results
results/           printed outputs (.txt) and arrays (.npz) of every run
figures/           all figures, including those in this README
requirements.txt
LICENSE
```

## References

- B. Zaar, I. Pusztai, I. Ekmark and T. Fülöp (2026). *An analytical criterion for significant runaway electron generation in activated tokamaks.* [arXiv:2603.20485](https://arxiv.org/abs/2603.20485). Code: [chalmersplasmatheory/Zcriterion](https://github.com/chalmersplasmatheory/Zcriterion).
- I. Pusztai, I. Ekmark, H. Bergström, P. Halldestam, P. Jansson, M. Hoppe, O. Vallhagen and T. Fülöp (2023). *Bayesian optimization of massive material injection for disruption mitigation in tokamaks.* J. Plasma Phys. 89(2). [doi:10.1017/S0022377823000193](https://doi.org/10.1017/S0022377823000193), [arXiv:2302.01260](https://arxiv.org/abs/2302.01260).
- M. Hoppe, O. Embreus and T. Fülöp (2021). *DREAM: A fluid-kinetic framework for tokamak disruption runaway electron simulations.* Comput. Phys. Commun. 268, 108098.
- A. Saltelli, P. Annoni, I. Azzini, F. Campolongo, M. Ratto and S. Tarantola (2010). *Variance based sensitivity analysis of model output. Design and estimator for the total sensitivity index.* Comput. Phys. Commun. 181, 259–270.
- M. J. W. Jansen (1999). *Analysis of variance designs for model output.* Comput. Phys. Commun. 117, 35–43.

## License and credits

The code in this repository is released under the MIT License (see `LICENSE`). It uses, but does not include, the `Zcriterion` package by Zaar *et al.* (MIT License), which `requirements.txt` installs from its own repository together with the atomic data it ships with. The 1D DREAM edge and the plotted $\mathcal{Z} = 0$ line in `results/fig5a_reference.npz` were extracted from Fig. 5a of Zaar *et al.* (2026). This is independent work, not affiliated with or endorsed by the authors of the paper or the package.
