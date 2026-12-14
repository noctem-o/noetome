# Figures

The README's figures are SVG files in [`docs/assets`](../assets). Each is
editable text with no raster images, and each uses the palette of the
[Noetome emblem](../assets/noetome-layered-emblem.svg) exactly: `#0d1117`
ground, the five layer tones from `#504f4c` to `#ebe0cb`, champagne `#cbaf88`
for trajectories and ivory `#f0e5d2` for text. Three tones are added: muted
grey `#9d9b94` for secondary text, and `#262b33` and `#11161d` for rules and
panels just above the ground. The emblem's own values are used in place of the
nominal identity colours, champagne `#c5ab87` and ivory `#eee5d5`. The figures
carry their own dark ground, so they read the same in GitHub's light and dark
themes.

## Data figures

[`generate.py`](generate.py) produces both data figures. It uses only the
Python standard library, runs no inference and reads no private evidence. Its
output is byte-deterministic, and before writing it checks the scientific
statements each figure makes against the source, along with every plotted
coordinate.

```sh
python docs/figures/generate.py           # regenerate
python docs/figures/generate.py --check   # exit 1 if a committed figure is stale
```

### `pilot-response.svg`

| | |
|---|---|
| Source | [`results/curve.csv`](../../results/curve.csv), added in `19371cb`; SHA-256 `18e33b61…89ce4e28` |
| Plotted | `FP64` rows: `alpha` × 100 as removal (%), `effect` as the measured change, `prediction` as the extrapolated FP64 slope; `strict` rows at 52% and 53% as markers |
| Transformations | Doses scaled to per cent. No smoothing, interpolation or resampling. The inset shows the same rows from 50% to 55% |
| Checked | 101 doses per profile on a common grid; a sign change between 52% and 53% in all three profiles; prediction negative and measurement positive at 100%; token 346 the winner at every dose |
| Replaces | The README's use of [`results/response.svg`](../../results/response.svg) (matplotlib, 001A), which stays in place as the historical figure |

### `numerical-resolution.svg`

| | |
|---|---|
| Source | [`results/001d/audit.json`](../../results/001d/audit.json), added in `8e4f23b`; SHA-256 `e725d0df…370593d3` |
| Plotted | Largest absolute logit difference from R2. Strict FP32 and Phase64: `phase_e_distributional_and_mechanisms.groups_all` (162 unedited trajectories). Native FP64: `phase_f_independent_reconciliation.raw_maxes_from_disk.fp64_r2_logits` (maximum over all 267, attained on an unedited trajectory) |
| Transformations | Base-10 logarithmic axis from 10⁻¹⁴ to 10⁻³. The C1 limit, 5 × 10⁻¹², is drawn for FP64 alone, since it applies to no other profile |
| Checked | n = 162; FP64 maximum on a `/base` trajectory; zero FP64–R2 exceedances over 267 trajectories; FP64 inside the limit; values equal to those in [001D](../001D.md); ratio of maxima between 10⁹ and 10¹⁰ |
| Limitations, stated in the figure | Observed maxima on one finite, correlated panel; not error bounds; no qualification of other inputs, builds or models |

## Conceptual figures

[`instrument-anatomy.svg`](../assets/instrument-anatomy.svg) is drawn by hand
and labelled as conceptual. It shows how the parts of the instrument relate,
not how the code is organised, and it contains no data.

[`noetome-layered-emblem-refined.svg`](../assets/noetome-layered-emblem-refined.svg)
is the README banner. Its layers, trajectory, observation point, colours and
geometry are identical to the [original emblem](../assets/noetome-layered-emblem.svg).
Only the wordmark changes: a polygon trace becomes the matching
glyph outlines of Noto Serif Regular (SIL Open Font License 1.1), fitted to
the original letter positions. The original file and the
[historical logo](../assets/noetome.svg) are unchanged.
