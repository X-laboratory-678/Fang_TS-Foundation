"""Rebuild the two-panel README diagram from local forecast records.

Run python scripts/draw_architecture.py from a checkout with NumPy installed.
The input and forecast thumbnails each use their own scale. The final plot
shows history and forecast on one scale.
"""
import json
from html import escape
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "v8/work"
OUT = ROOT / "docs/assets/tsfoundation_architecture.svg"
INK, BLUE, PURPLE = "#1E293B", "#1A1B7A", "#30246F"
LILAC, ROSE, GOLD = "#EAEBF4", "#F1EAEF", "#FFF1A8"
PINK, GRAY, WHITE = "#B44F87", "#536480", "#FFFFFF"


def records():
    """Use the article's bicycle example, plus the first locally adapted forecast."""
    examples = json.loads((WORK / "scores/examples.json").read_text())
    series = {e["domain"]: e for e in examples}
    bike = series["mobility"]
    fits = []
    for seed in (11, 29, 47):
        path = WORK / f"inputs/predictions/llama_v25_h24_s{seed}/test_stage1.npz"
        with np.load(path, allow_pickle=False) as z:
            i = np.flatnonzero(z["ids"] == bike["window"]).item()
            fits.append(z["y_q"][i].astype(float))
    q = np.mean(fits, axis=0)
    if not (q.shape == (24, 5) and np.isfinite(q).all() and (np.diff(q, axis=1) >= 0).all()):
        raise ValueError("Expected five finite, ordered forecast quantiles per step")
    for i, key in [(0, "lower"), (2, "median"), (4, "upper")]:
        np.testing.assert_allclose(q[:, i], bike[key], rtol=1e-12, atol=1e-12)
    with np.load(WORK / "inputs/matched/target_512.npz", allow_pickle=False) as z:
        local = np.mean([z[f"TSF|{seed}"][0] for seed in (11, 29, 47)], axis=0, dtype=float)
    return series, q, local


class Diagram:
    def __init__(self):
        self.svg = [
            """<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="668"
     viewBox="0 0 1120 668" role="img" aria-labelledby="title desc"
     font-family="Arial, Liberation Sans, Helvetica, sans-serif" text-anchor="middle">
  <title id="title">TS-Foundation | Shared training, local adaptation and forecasting</title>
  <desc id="desc">A shared predictor learns from many domains. Familiar domains can calibrate
  outputs, while external tasks can update adapters and numerical layers. At each step
  a query controls the weights of twelve historical trajectories, a median correction and
  positive quantile gaps. The output is an ordered forecast in the original units.
  The indigo curve shows the median. The inner and outer bands show the central
  50% and 80% prediction intervals for an archived bicycle rental forecast.</desc>
  <defs>"""
        ]
        for name, color in [("arrow", INK), ("accent", PINK)]:
            self.add(
                f'<marker id="{name}" viewBox="0 0 10 10" refX="9" refY="5" '
                f'markerWidth="6.5" markerHeight="6.5" orient="auto">'
                f'<path d="M0 1 9 5 0 9Z" fill="{color}"/></marker>'
            )
        self.add("</defs>")
        self.box(0, 0, 1120, 668, WHITE, "none", 12)

    def add(self, s):
        self.svg.append("  " + s)

    def box(self, x, y, w, h, fill=WHITE, edge=INK, r=0):
        self.add(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" '
            f'fill="{fill}" stroke="{edge}" stroke-width="1.25"/>'
        )

    def label(self, x, y, text, size=12, color=INK, *, bold=False, italic=False, angle=0):
        style = ' font-weight="700"' if bold else ""
        if italic:
            style += ' font-style="italic"'
        if angle:
            style += f' transform="rotate({angle} {x} {y})"'
        self.add(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}"{style}>'
            f"{escape(text)}</text>"
        )

    def line(self, d, color=INK, width=1.2, *, arrow=False, dashed=False):
        attrs = ' stroke-dasharray="3 3"' if dashed else ""
        if arrow:
            attrs += ' marker-end="url(#accent)"' if color == PINK else ' marker-end="url(#arrow)"'
        self.add(
            f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" '
            f'stroke-linecap="round" stroke-linejoin="round"{attrs}/>'
        )

    def arrow(self, d, color=INK):
        self.line(d, color, 1.6, arrow=True)

    def title(self, x, y, text):
        self.label(x, y, text, 16, BLUE, bold=True)

    def caption(self, x, title, detail):
        self.label(x, 608, title, 14.2, BLUE, bold=True)
        self.label(x, 630, detail, 12.2, BLUE, italic=True)

    def model(self, x, y, first, second):
        self.box(x - 82, y - 35, 164, 70, r=6)
        self.add(f'<circle cx="{x-56}" cy="{y-16}" r="8.2" stroke="{PURPLE}" fill="{LILAC}"/>')
        self.line(f"M{x-62} {y-16} q3 -9 6 0 t6 0", PURPLE, 1.55)
        self.label(x + 10, y - 11, "TS-Foundation", 14, bold=True)
        self.label(x, y + 8, first)
        self.label(x, y + 24, second)

    @staticmethod
    def points(values, x, y, width, height, limits=None):
        lo, hi = limits if limits is not None else (min(values), max(values))
        if not (np.isfinite(values).all() and hi > lo):
            raise ValueError("The figure requires finite curves and a nonzero axis range")
        xx = np.linspace(x, x + width, len(values))
        yy = y + height * (hi - np.asarray(values)) / (hi - lo)
        return [f"{px:.2f},{py:.2f}" for px, py in zip(xx, yy)]

    def curve(self, values, x, y, width, height, color=PURPLE, lw=1.65, limits=None):
        pts = self.points(values, x, y, width, height, limits)
        self.line("M" + " ".join(pts), color, lw)

    def forecast(self, q, x, y, w, h, history=None):
        lo, hi = q.min(), q.max()
        start = x
        if history is not None:
            lo, hi = min(lo, min(history)), max(hi, max(history))
            start += w / 2
            self.curve(history, x, y, w / 2 - 2, h, GRAY, 1.8, (lo, hi))
            self.line(f"M{start} {y-6} v{h+12}", "#98A0BC", 1, dashed=True)
            w /= 2
        for a, b, fill in [(0, 4, "#FFF2B3"), (1, 3, "#F3CC56")]:
            upper = self.points(q[:, b], start, y, w, h, (lo, hi))
            lower = self.points(q[:, a], start, y, w, h, (lo, hi))
            self.add(f'<polygon fill="{fill}" points="{" ".join(upper+lower[::-1])}"/>')
        self.curve(q[:, 2], start, y, w, h, PURPLE, 2, (lo, hi))


def training(g, series, q, local):
    g.add('<g id="training">')
    g.label(18, 34, "a", 21, bold=True)
    g.title(298, 22, "TS-Foundation learns to forecast across domains")
    g.title(298, 42, "from simulated and observed series")
    g.box(42, 56, 512, 228, LILAC, "none", 14)
    g.box(62, 81, 178, 90)
    g.line("M154 81 V171 M62 111 H240 M62 141 H240")
    for i, (label, key) in enumerate(
        [
            ("Electricity", "electricity"),
            ("Air quality", "environment"),
            ("Bike rentals", "mobility"),
        ]
    ):
        g.label(108, 100 + i * 30, label, 12.5)
        g.curve(series[key]["history"][-36:], 162, 88 + i * 30, 70, 16)
    g.label(151, 189, "Example histories", 12.3, BLUE, italic=True)
    g.arrow("M245 126 H269")
    g.model(356, 126, "Train adapters and", "numerical layers")
    g.arrow("M443 126 H461")
    g.label(499, 92, "Quantiles", 12.4)
    g.forecast(q, 468, 100, 63, 47)
    g.line("M466 151 H534", GRAY, 1)
    g.box(77, 218, 148, 36, r=6)
    g.label(151, 240, "Observed targets", 13)
    g.arrow("M230 236 H254")
    g.box(259, 207, 194, 58, r=6)
    g.label(356, 230, "Training loss", 13.5, bold=True)
    g.label(356, 250, "Pinball loss + change error", 12.3)
    g.arrow("M500 157 V236 H458")
    g.arrow("M356 202 V166", PINK)
    g.add("</g>")

    g.add('<g id="adaptation">')
    g.title(840, 22, "The shared model adapts to a target domain")
    g.title(840, 42, "using earlier observations")
    g.box(584, 56, 512, 228, ROSE, "none", 14)
    g.box(604, 81, 178, 90)
    g.box(716, 126, 66, 45, GOLD)
    g.line("M716 81 V171 M604 126 H782")
    g.label(660, 108, "Earlier windows", 12.5)
    g.label(749, 108, "Targets", 12.5)
    g.label(660, 153, "New history", 12.5)
    g.label(749, 155, "?", 18, bold=True)
    g.arrow("M787 126 H811")
    g.model(898, 126, "Shared model or", "locally adapted copy")
    g.arrow("M985 126 H1003")
    g.label(1041, 92, "Forecast", 12.4)
    g.curve(local, 1010, 104, 63, 41, PURPLE, 2.1)
    g.line("M1008 151 H1076", GRAY, 1)
    g.box(604, 204, 472, 61, WHITE, "#8E7486", 6)
    g.line("M840 212 V257", "#A28598", 1, dashed=True)
    g.label(722, 227, "Familiar domains", 13.5, bold=True)
    g.label(722, 247, "Calibrate if validation error falls", 12.1)
    g.label(958, 227, "External tasks", 13.5, bold=True)
    g.label(958, 247, "Fit adapters and numerical layers", 12.1)
    g.line("M722 199 V186 H958 V199", PINK, 1.6)
    g.arrow("M898 186 V166", PINK)
    g.add("</g>")


def inputs(g, history):
    g.add('<g id="input-tokens">')
    g.box(63, 362, 178, 43, r=4)
    g.label(96, 388, "History", 13, bold=True)
    g.curve(history, 127, 370, 105, 26, PURPLE, 1.5)
    g.arrow("M152 409 V423")
    g.box(63, 427, 178, 87)
    g.line("M63 456 H241 M63 485 H241")
    patches = [("Coarse", 8, 12), ("Fine", 24, 4), ("Recent", 6, 12)]
    for i, (name, count, pitch) in enumerate(patches):
        g.label(98, 446 + i * 29, name, 12.5)
        for j in range(count):
            g.box(
                228 - (count - j) * pitch,
                434 + i * 29,
                10 if pitch == 12 else 3,
                15,
                PURPLE if j % 2 else "#928BC0",
                "none",
            )
    g.box(63, 525, 178, 26, GOLD)
    g.label(152, 542, "Task description", 12.5, bold=True)
    g.box(63, 558, 178, 26, "#FFF9D9")
    g.label(152, 575, "Forecast steps", 12.5)
    g.arrow("M246 497 H273")
    g.caption(152, "Multiscale inputs", "History patches and task context")
    g.add("</g>")

    g.add('<g id="shared-model">')
    for x, text, fill in [
        (278, "Task prompt", GOLD),
        (320, "Patches + stats", WHITE),
        (362, "Step queries", "#FFF9D9"),
    ]:
        g.box(x, 433, 34, 127, fill, INK, 4)
        g.label(x + 21.5, 497, text, 13.4, bold=True, angle=-90)
    g.arrow("M295 428 Q343 388 387 428", PINK)
    g.arrow("M337 428 Q355 410 372 428", PINK)
    g.arrow("M401 497 H426")
    g.box(431, 422, 38, 149, PURPLE, PURPLE, 4)
    g.label(454.5, 497, "Frozen backbone", 13, WHITE, bold=True, angle=-90)
    g.box(474, 422, 31, 149, WHITE, PURPLE, 4)
    g.label(494, 497, "Low-rank adapters", 13, PURPLE, bold=True, angle=-90)
    g.caption(391, "Shared language model", "One query per forecast step")
    g.add("</g>")


def readout(g, history, q):
    g.add('<g id="numerical-head">')
    g.arrow("M246 383 H542")
    g.label(394, 373, "Examples of candidate trajectories", 12.2, BLUE, italic=True)
    g.box(547, 354, 267, 53, r=4)
    g.line("M636 354 V407 M725 354 V407")
    # The displayed bicycle histories are hourly. Show three of the historical
    # candidates from features_v25, in original units before normalization.
    median = np.median(history.reshape(4, 24), axis=0)
    for i, (name, trace) in enumerate(
        [("Last cycle", history[-24:]), ("Cycle median", median), ("Earlier cycle", history[:24])]
    ):
        g.curve(trace, 558 + 89 * i, 361, 67, 21)
        g.label(591.5 + 89 * i, 398, name, 11.5)
    g.arrow("M758 411 V427")
    g.line("M510 501 H527 M527 451 V551", width=1.6)
    g.arrow("M527 451 H542")
    g.arrow("M527 501 H542")
    g.arrow("M527 551 H542")
    g.box(547, 432, 132, 38, r=5)
    g.label(613, 456, "Pattern weights", 13, bold=True)
    g.arrow("M684 451 H698")
    g.box(703, 432, 111, 38, PURPLE, PURPLE, 5)
    g.label(758, 456, "Weighted sum", 13, WHITE, bold=True)
    g.arrow("M758 475 V485")
    g.box(547, 482, 155, 38, r=5)
    g.label(624.5, 506, "Median correction", 13, bold=True)
    g.arrow("M707 501 H740")
    g.add(f'<circle cx="758" cy="501" r="12.5" fill="white" stroke="{INK}" stroke-width="1.4"/>')
    g.line("M753 501 H763 M758 496 V506", width=1.8)
    g.arrow("M775 501 H851")
    g.label(813, 491, "Median", 12.2, BLUE, italic=True)
    g.box(547, 532, 155, 38, r=5)
    g.label(624.5, 556, "Quantile gaps", 13, bold=True)
    g.arrow("M707 551 H851")
    g.caption(680, "Dynamic weighting", "Weights vary with history and forecast step")
    g.add("</g>")

    g.add('<g id="forecast">')
    g.box(856, 376, 220, 194, r=7)
    g.label(917, 403, "History", 12.5, GRAY, bold=True)
    g.label(1014, 403, "Forecast", 12.5, PURPLE, bold=True)
    g.forecast(q, 869, 424, 194, 89, history[-24:])
    g.line("M869 523 H1063", "#A4ABC0", 1)
    g.line("M877 546 H895", PURPLE, 2.2)
    g.label(921, 550, "Median", 12)
    g.box(957, 537, 23, 16, "#FFF2B3", "none")
    g.box(957, 541, 23, 8, "#F3CC56", "none")
    g.label(1021, 550, "Intervals", 12)
    g.caption(966, "Ordered quantiles", "Forecasts in the original units")
    g.add("</g>")


def main():
    series, q, local = records()
    history = np.array(series["mobility"]["history"])
    g = Diagram()
    training(g, series, q, local)
    g.label(18, 323, "b", 21, bold=True)
    g.title(
        569, 322, "How TS-Foundation turns a task description and past observations into a forecast"
    )
    g.box(42, 338, 1054, 314, LILAC, "none", 14)
    inputs(g, history)
    readout(g, history, q)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(g.svg + ["</svg>", ""]), encoding="utf-8")


if __name__ == "__main__":
    main()
