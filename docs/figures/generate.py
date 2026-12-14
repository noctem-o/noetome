"""Regenerate Noetome's data figures from committed results.

Standard library only. Nothing here imports the instrument, runs inference or
reads private evidence. Each figure is a pure function of one committed file:

  docs/assets/pilot-response.svg       <- results/curve.csv
  docs/assets/numerical-resolution.svg <- results/001d/audit.json

Run from the repository root:

  python docs/figures/generate.py            # write both SVGs
  python docs/figures/generate.py --check    # fail if the committed SVGs differ

The output is byte-deterministic. Every plotted coordinate is mapped back to
data space and compared with its source value before anything is written.
"""

import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "docs" / "assets"

# Palette sampled from docs/assets/noetome-layered-emblem.svg.
PAPER = "#0d1117"
LAYERS = ("#504f4c", "#726e67", "#8f8b82", "#b6aea0", "#ebe0cb")
TRAJECTORY = "#cbaf88"
IVORY = "#f0e5d2"
MUTED = "#9d9b94"
RULE = "#262b33"
FAINT = "#1b2028"

SERIF = "Georgia, 'Iowan Old Style', 'Palatino Linotype', 'Noto Serif', 'DejaVu Serif', serif"
SANS = "'Helvetica Neue', Helvetica, Arial, 'Liberation Sans', 'DejaVu Sans', sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, 'Liberation Mono', 'DejaVu Sans Mono', monospace"

def esc(text):
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def markup(body, size):
    """Escape text; write ^{...} as a true superscript using tspans."""
    out, rest, rise = [], body, n(size * 0.38)
    while "^{" in rest:
        head, tail = rest.split("^{", 1)
        sup, rest = tail.split("}", 1)
        out.append(esc(head))
        out.append(f'<tspan dy="-{rise}" font-size="{n(size * 0.7)}">{esc(sup)}</tspan>')
        if rest:
            out.append(f'<tspan dy="{rise}">')
            out.append(esc(rest))
            out.append("</tspan>")
            rest = ""
    out.append(esc(rest))
    return "".join(out)


def signed(value, digits):
    """Fixed-point text with a typographic minus."""
    return f"{value:+.{digits}f}".replace("-", "−")


def power(exponent):
    return "10^{" + str(exponent).replace("-", "−") + "}"


def scientific(value, digits=3):
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    return f"{mantissa} × {power(int(exponent))}"


def n(value):
    """Coordinates with two decimals, trailing zeros removed."""
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


class Canvas:
    def __init__(self, width, height, title, desc):
        self.width, self.height = width, height
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}" role="img" aria-labelledby="title desc">',
            f'  <title id="title">{esc(title)}</title>',
            f'  <desc id="desc">{esc(desc)}</desc>',
            f'  <rect width="{width}" height="{height}" fill="{PAPER}"/>',
        ]

    def add(self, element):
        self.parts.append("  " + element)

    def text(self, x, y, body, size, fill=IVORY, family=SANS, anchor="start", weight=None, spacing=None, style=None, halo=False):
        attrs = [f'x="{n(x)}"', f'y="{n(y)}"', f'font-family="{family}"', f'font-size="{size}"', f'fill="{fill}"']
        if anchor != "start":
            attrs.append(f'text-anchor="{anchor}"')
        if weight:
            attrs.append(f'font-weight="{weight}"')
        if spacing:
            attrs.append(f'letter-spacing="{spacing}"')
        if style:
            attrs.append(f'font-style="{style}"')
        if halo:
            # A separate, hidden copy underneath. A halo stroked on the text itself would let
            # each superscript's stroke paint over the glyph before it.
            under = [a for a in attrs if not a.startswith("fill=")]
            under.append(f'fill="{PAPER}" stroke="{PAPER}" stroke-width="6" stroke-linejoin="round" aria-hidden="true"')
            self.add(f'<text {" ".join(under)}>{markup(body, size)}</text>')
        self.add(f'<text {" ".join(attrs)}>{markup(body, size)}</text>')

    def clip(self, name, x, y, w, h):
        self.add(f'<clipPath id="{name}"><rect x="{n(x)}" y="{n(y)}" width="{n(w)}" height="{n(h)}"/></clipPath>')

    def line(self, x1, y1, x2, y2, stroke, width=1, dash=None):
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<path d="M{n(x1)} {n(y1)}L{n(x2)} {n(y2)}" fill="none" stroke="{stroke}" '
            f'stroke-width="{width}"{extra}/>'
        )

    def polyline(self, points, stroke, width, dash=None, clip=None):
        d = "M" + "L".join(f"{n(x)} {n(y)}" for x, y in points)
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        if clip:
            extra += f' clip-path="url(#{clip})"'
        self.add(
            f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{width}" '
            f'stroke-linejoin="round" stroke-linecap="round"{extra}/>'
        )

    def circle(self, x, y, r, fill, stroke=None, width=None):
        extra = f' stroke="{stroke}" stroke-width="{width}"' if stroke else ""
        self.add(f'<circle cx="{n(x)}" cy="{n(y)}" r="{n(r)}" fill="{fill}"{extra}/>')

    def header(self, kicker, title, subtitle):
        self.text(48, 54, kicker, 12.5, TRAJECTORY, SANS, spacing="2.6", weight="600")
        self.text(46, 94, title, 28, IVORY, SERIF)
        self.text(48, 124, subtitle, 15, MUTED)

    def svg(self):
        return "\n".join(self.parts + ["</svg>"]) + "\n"


class Scale:
    def __init__(self, d0, d1, p0, p1, log=False):
        self.log = log
        self.d0, self.d1 = (math.log10(d0), math.log10(d1)) if log else (d0, d1)
        self.p0, self.p1 = p0, p1

    def __call__(self, value):
        v = math.log10(value) if self.log else value
        return self.p0 + (v - self.d0) * (self.p1 - self.p0) / (self.d1 - self.d0)

    def invert(self, pixel):
        v = self.d0 + (pixel - self.p0) * (self.d1 - self.d0) / (self.p1 - self.p0)
        return 10**v if self.log else v


def require(condition, message):
    if not condition:
        raise SystemExit(f"figure check failed: {message}")


def roundtrip(scale, value, pixel):
    """The written coordinate (rounded to 0.01 px) must map back to the source value.

    The tolerance is the data distance spanned by 0.006 px: anything larger
    would mean the drawing, not the rounding, moved the point.
    """
    written = float(n(pixel))
    back = scale.invert(written)
    span = abs(scale.d1 - scale.d0) / abs(scale.p1 - scale.p0) * 0.006
    error = abs(math.log10(back) - math.log10(value)) if scale.log else abs(back - value)
    require(error <= span, f"{value} drawn at {written} maps back to {back}")


# --------------------------------------------------------------------------
# Pilot 3 response curve, restyled from results/curve.csv
# --------------------------------------------------------------------------


def pilot_response():
    source = ROOT / "results" / "curve.csv"
    with source.open(newline="") as f:
        rows = list(csv.DictReader(f))

    def series(profile, key):
        return [float(r[key]) for r in rows if r["profile"] == profile]

    alpha = [100 * a for a in series("FP64", "alpha")]
    measured = series("FP64", "effect")
    predicted = series("FP64", "prediction")
    strict = series("strict", "effect")
    reverse = series("reverse", "effect")
    require(len(alpha) == len(strict) == len(reverse) == 101, "expected 101 doses per profile")
    require(all(abs(a - i) < 1e-9 for i, a in enumerate(alpha)), "expected hundredths of a full dose")
    require(series("strict", "alpha") == series("FP64", "alpha") == series("reverse", "alpha"), "dose grids differ")
    # The scientific statements the figure illustrates, checked on the source.
    require(predicted[-1] < 0 < measured[-1], "full removal: prediction negative, measurement positive")
    for profile in (measured, strict, reverse):
        require(profile[52] < 0 < profile[53], "sign change between 52% and 53%")
    require({r["winner"] for r in rows} == {"346"}, "token 346 wins at every sampled dose")

    c = Canvas(
        960,
        620,
        "Pilot 3: a local prediction and a measured effect of opposite sign",
        "Scaling the pre-O mix of block 0 head 3 at position 20 by 1 − α. The FP64 change in "
        "the fixed margin logit 346 − logit 385 first falls, crosses zero between 52% and 53% "
        "removal and reaches +0.08268 at full removal, while the local linear prediction from "
        "the initial slope reaches −0.11312. Strict FP32 and reversed-order FP32 agree on the "
        "signs at 52% and 53%. Data: results/curve.csv.",
    )
    c.header(
        "NOETOME · FIXED-TOKEN INTERVENTION · PILOT 3",
        "The local slope predicts the wrong sign",
        "Position 20 · block 0, head 3 · pre-O mix scaled by 1 − α · margin = logit 346 − logit 385",
    )

    # Main panel.
    x = Scale(0, 100, 104, 588)
    y = Scale(-0.16, 0.105, 470, 196)
    c.text(104, 172, "Change in the margin", 15, IVORY, SANS, weight="600")
    for tick in (-0.15, -0.10, -0.05, 0.0, 0.05, 0.10):
        c.line(x.p0, y(tick), x.p1, y(tick), RULE if tick else LAYERS[0], 1)
        c.text(x.p0 - 12, y(tick) + 5, signed(tick, 2) if tick else "0", 13, MUTED, MONO, anchor="end")
    for tick in range(0, 101, 20):
        c.text(x(tick), y.p0 + 26, f"{tick}%", 13, MUTED, MONO, anchor="middle")
    c.text((x.p0 + x.p1) / 2, y.p0 + 52, "Fraction of the head's contribution removed (α)", 13.5, MUTED, anchor="middle")

    line = [(x(a), y(v)) for a, v in zip(alpha, predicted)]
    c.polyline(line, MUTED, 2, dash="7 6")
    trace = [(x(a), y(v)) for a, v in zip(alpha, measured)]
    c.polyline(trace, TRAJECTORY, 2.8)
    for i in range(0, 101, 10):
        c.circle(x(alpha[i]), y(strict[i]), 4.6, PAPER, IVORY, 1.6)
        roundtrip(y, strict[i], y(strict[i]))
    for (a, v), (px, py) in zip(zip(alpha, measured), trace):
        roundtrip(x, a, px)
        roundtrip(y, v, py)
    for (a, v), (px, py) in zip(zip(alpha, predicted), line):
        roundtrip(y, v, py)

    c.text(x(100) - 4, y(measured[-1]) - 18, f"measured  {signed(measured[-1], 5)}", 14, TRAJECTORY, MONO, anchor="end", weight="600", halo=True)
    c.text(x(100) - 4, y(predicted[-1]) + 28, f"local prediction  {signed(predicted[-1], 5)}", 14, MUTED, MONO, anchor="end", weight="600", halo=True)
    cross_x = x(52.8)
    c.line(cross_x, y(0) - 7, cross_x, y(0) - 36, MUTED, 1)
    c.circle(cross_x, y(0), 3.2, IVORY)
    c.text(cross_x, y(0) - 44, "crosses zero near 52.8%", 13, IVORY, anchor="middle", halo=True)

    # Inset near the crossing.
    ix = Scale(51.35, 53.65, 690, 912)
    iy = Scale(-0.00128, 0.00068, 470, 196)
    c.text(690, 172, "Near the crossing", 15, IVORY, SANS, weight="600")
    for tick in (-0.001, -0.0005, 0.0, 0.0005):
        c.line(ix.p0, iy(tick), ix.p1, iy(tick), RULE if tick else LAYERS[0], 1)
        c.text(ix.p0 - 10, iy(tick) + 5, signed(tick, 4) if tick else "0", 12.5, MUTED, MONO, anchor="end")
    for tick in (52, 53):
        c.text(ix(tick), iy.p0 + 26, f"{tick}%", 13, MUTED, MONO, anchor="middle")
    c.clip("inset", ix.p0, iy.p1, ix.p1 - ix.p0, iy.p0 - iy.p1)
    window = [(ix(a), iy(v)) for a, v in zip(alpha, measured) if 50 <= a <= 55]
    c.polyline(window, TRAJECTORY, 2.6, clip="inset")
    for i in (52, 53):
        c.circle(ix(i), iy(strict[i]), 7, PAPER, IVORY, 1.8)
        c.circle(ix(i), iy(reverse[i]), 2.6, IVORY)
        roundtrip(iy, measured[i], iy(measured[i]))
        roundtrip(iy, strict[i], iy(strict[i]))
        roundtrip(iy, reverse[i], iy(reverse[i]))
    c.text(ix(52) + 14, iy(measured[52]) + 28, signed(measured[52], 6), 13, TRAJECTORY, MONO, weight="600", halo=True)
    c.text(ix(53) - 14, iy(measured[53]) - 20, signed(measured[53], 6), 13, TRAJECTORY, MONO, anchor="end", weight="600", halo=True)

    # Key: every series is named, so identity never rests on colour alone.
    ky = 556
    c.line(104, ky - 4, 134, ky - 4, TRAJECTORY, 2.8)
    c.text(142, ky + 1, "native FP64, 101 doses", 13, MUTED)
    c.line(310, ky - 4, 340, ky - 4, MUTED, 2, dash="7 6")
    c.text(348, ky + 1, "FP64 slope at α = 0, extrapolated", 13, MUTED)
    c.circle(578, ky - 4, 4.6, PAPER, IVORY, 1.6)
    c.text(590, ky + 1, "strict FP32", 13, MUTED)
    c.circle(686, ky - 4, 2.6, IVORY)
    c.text(696, ky + 1, "FP32, reversed dot order", 13, MUTED)
    c.text(48, 590, "Token 346 remains the winner at every sampled dose. Slope: FP64 centred difference at α = ±10^{−4}.", 12.5, MUTED)
    c.text(48, 608, "Source: results/curve.csv (NOETOME-001A) · drawn by docs/figures/generate.py", 12.5, LAYERS[2])
    return c.svg()


# --------------------------------------------------------------------------
# Numerical resolution on the C1 panel, from results/001d/audit.json
# --------------------------------------------------------------------------


def numerical_resolution():
    source = ROOT / "results" / "001d" / "audit.json"
    audit = json.loads(source.read_text())
    unedited = audit["phase_e_distributional_and_mechanisms"]["groups_all"]
    disk = audit["phase_f_independent_reconciliation"]["raw_maxes_from_disk"]
    states = audit["phase_c_single_prospective_confirmation"]["states_summary"]

    strict = unedited["strict_max"]
    phase64 = unedited["phase_max"]
    fp64, fp64_where = disk["fp64_r2_logits"]
    require(unedited["n"] == 162, "strict and Phase64 maxima are over the 162 unedited trajectories")
    # The FP64 maximum is over all 267 trajectories and occurred on an unedited
    # one, so it is also the maximum over the same 162-trajectory domain.
    require(fp64_where.endswith("/base"), "FP64 logit maximum lies on an unedited trajectory")
    require(states["fp64_r2"]["over"] == 0 and states["fp64_r2"]["trajectories"] == 267, "FP64 v R2 gate")
    limit = 5e-12  # docs/001C-PROTOCOL.md, "Absolute rules chosen on calibration", logits
    require(fp64 < limit, "FP64 logit maximum is inside the frozen C1 logit limit")
    require(abs(strict - 2.4689e-4) < 5e-9 and abs(fp64 - 1.2457e-13) < 5e-18, "values as published in docs/001D.md")

    c = Canvas(
        960,
        560,
        "Observed logit discrepancy from R2 on the C1 panel",
        f"Largest absolute difference between each native engine profile and the R2 FP64 reference "
        f"over every position and all 512 logits of the 162 unedited C1 trajectories, on a "
        f"logarithmic axis. Strict FP32 {strict:.4e}; Phase64 {phase64:.4e}; native FP64 {fp64:.4e}, "
        f"inside the frozen C1 logit limit of 5e-12. Observed maxima on a finite panel, not error "
        f"bounds. Data: results/001d/audit.json.",
    )
    c.header(
        "NOETOME · PROSPECTIVE C1 CONFIRMATION · NUMERICAL RESOLUTION",
        "How far each arithmetic profile lands from R2",
        "Largest absolute logit difference · 162 unedited trajectories · every position × 512 logits",
    )

    x = Scale(1e-14, 1e-3, 290, 910, log=True)
    top, bottom = 168, 404
    for e in range(-14, -2):
        c.line(x(10.0**e), top, x(10.0**e), bottom, RULE, 1)
        c.text(x(10.0**e), bottom + 26, power(e), 13.5, MUTED, SANS, anchor="middle")
    c.text((x.p0 + x.p1) / 2, bottom + 56, "Absolute difference from R2, logit units (logarithmic scale)", 13.5, MUTED, anchor="middle")
    c.text(x.p0 - 6, bottom + 56, "← closer", 12.5, LAYERS[2])
    c.text(x.p1 + 6, bottom + 56, "further →", 12.5, LAYERS[2], anchor="end")

    rows = [
        (212, "Strict FP32", "upstream-matching binary32", strict),
        (282, "Phase64", "diagnostic binary32 variant", phase64),
        (352, "Native FP64", "binary64 engine profile", fp64),
    ]
    for cy, name, note, value in rows:
        c.text(48, cy - 2, name, 16, IVORY, weight="600")
        c.text(48, cy + 18, note, 13, MUTED)
        # A neutral row rule, not a bar: on a log axis length from an arbitrary floor means nothing.
        c.line(x.p0, cy, x.p1, cy, LAYERS[0], 1, dash="1 5")
        px = x(value)
        roundtrip(x, value, px)
        c.circle(px, cy, 7.5, TRAJECTORY, PAPER, 2.5)
        label = scientific(value, 3)
        if px > 700:
            c.text(px - 16, cy - 15, label, 14.5, IVORY, MONO, anchor="end", weight="600", halo=True)
        else:
            c.text(px + 16, cy - 15, label, 14.5, IVORY, MONO, weight="600", halo=True)

    # Frozen C1 limit for the FP64 comparison.
    lx = x(limit)
    roundtrip(x, limit, lx)
    c.line(lx, 344, lx, 372, IVORY, 1.6, dash="3 3")
    c.text(lx + 8, 384, "frozen C1 logit limit, 5 × 10^{−12}", 12.5, IVORY, halo=True)

    ratio = strict / fp64
    require(1e9 < ratio < 1e10, "ratio of observed maxima is about nine orders of magnitude")
    c.text(48, 486, f"The strict FP32 and native FP64 maxima differ by a factor of about {ratio / 1e9:.1f} × 10^{{9}}, nine orders of magnitude.", 13, MUTED)
    c.text(48, 506, "Both are maxima observed on a finite panel: not error bounds, and not guarantees for other inputs, builds or models.", 13, MUTED)
    c.text(48, 540, "Source: results/001d/audit.json (NOETOME-001D) · limit: docs/001C-PROTOCOL.md · drawn by docs/figures/generate.py", 12.5, LAYERS[2])
    return c.svg()


FIGURES = {
    "pilot-response.svg": pilot_response,
    "numerical-resolution.svg": numerical_resolution,
}


def main(argv):
    check = "--check" in argv
    stale = []
    for name, build in FIGURES.items():
        path = ASSETS / name
        svg = build()
        if check:
            if not path.exists() or path.read_text() != svg:
                stale.append(name)
        else:
            path.write_text(svg)
            print(f"wrote {path.relative_to(ROOT)}")
    if stale:
        raise SystemExit("stale figures: " + ", ".join(stale))
    if check:
        print("figures match their sources")


if __name__ == "__main__":
    main(sys.argv[1:])
