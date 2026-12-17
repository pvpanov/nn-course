"""Figures of stateful-nets-s3.html (module m04: LRU and RG-LRU). Stdlib only.

    python -I make_m04_figures.py [--inject <page.html>]

Every plotted value is computed here from the functions of m04_lru_numbers.py; the measured scales of the last
figure are read from m04_lru_verified.json (written by that script's simulation). Inline SVG styled by the page's
fig-* and s-* classes, so it follows light and dark. --inject fills the <!--FIG:name--> ... <!--ENDFIG:name-->
markers of the page.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from m04_lru_numbers import AC, A_LONG, A_SHORT, A_VERY, RHO, gamma, gate_keep, level_const, var_ar1  # noqa: E402

DEFAULT_PAGE = HERE.parent / "page" / "stateful-nets-s3.html"
VERIFIED = HERE / "m04_lru_verified.json"


class Plot:
    def __init__(self, x0, x1, y0, y1, left=64.0, right=650.0, topy=22.0, boty=206.0, ylog=False):
        self.x0, self.x1, self.y0, self.y1 = x0, x1, y0, y1
        self.l, self.r, self.t, self.b = left, right, topy, boty
        self.ylog = ylog

    def px(self, x: float) -> float:
        return self.l + (x - self.x0) / (self.x1 - self.x0) * (self.r - self.l)

    def py(self, y: float) -> float:
        if self.ylog:
            f = (math.log(y) - math.log(self.y0)) / (math.log(self.y1) - math.log(self.y0))
        else:
            f = (y - self.y0) / (self.y1 - self.y0)
        return self.b - f * (self.b - self.t)

    def pt(self, x: float, y: float) -> str:
        return f"{self.px(x):.1f},{self.py(y):.1f}"

    def axes(self, xticks, yticks, xlabel: str, ylabel: str, xfmt=lambda v: f"{v:g}", yfmt=lambda v: f"{v:g}") -> str:
        out = [f'<line x1="{self.l}" y1="{self.b}" x2="{self.r}" y2="{self.b}" class="fig-axis"/>',
               f'<line x1="{self.l}" y1="{self.t}" x2="{self.l}" y2="{self.b}" class="fig-axis"/>']
        for v in xticks:
            out.append(f'<line x1="{self.px(v):.1f}" y1="{self.b}" x2="{self.px(v):.1f}" y2="{self.b + 4}" class="fig-axis"/>')
            out.append(f'<text x="{self.px(v):.1f}" y="{self.b + 17}" class="fig-tick" text-anchor="middle">{xfmt(v)}</text>')
        for v in yticks:
            out.append(f'<line x1="{self.l}" y1="{self.py(v):.1f}" x2="{self.r}" y2="{self.py(v):.1f}" class="fig-grid"/>')
            out.append(f'<text x="{self.l - 8}" y="{self.py(v) + 4:.1f}" class="fig-tick" text-anchor="end">{yfmt(v)}</text>')
        out.append(f'<text x="{(self.l + self.r) / 2:.1f}" y="{self.b + 36}" class="fig-lbl" text-anchor="middle">{xlabel}</text>')
        out.append(f'<text x="{self.l}" y="{self.t - 8}" class="fig-lbl">{ylabel}</text>')
        return "\n  ".join(out)

    def curve(self, fn, cls: str, xs) -> str:
        return f'<polyline points="{" ".join(self.pt(x, fn(x)) for x in xs)}" class="{cls}"/>'

    def dot(self, x: float, y: float, cls: str, r: float = 3.6) -> str:
        return f'<circle cx="{self.px(x):.1f}" cy="{self.py(y):.1f}" r="{r}" class="{cls}"/>'


def fig_weights() -> str:
    """Weight gamma(a) a^k that the normalised unit puts on the input k steps back, for a = 0.9 and a = 0.99."""
    p = Plot(0, 120, 0.0, 0.5, boty=200.0)
    ws = lambda k: gamma(A_SHORT) * A_SHORT ** k
    wl = lambda k: gamma(A_LONG) * A_LONG ** k
    ks = [i * 0.5 for i in range(0, 241)]
    cross = math.log(gamma(A_LONG) / gamma(A_SHORT)) / math.log(A_SHORT / A_LONG)
    body = [p.axes([0, 20, 40, 60, 80, 100, 120], [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
                   "k: how many steps back the input lies", "weight on that input, γ·aᵏ"),
            p.curve(ws, "s-main", ks), p.curve(wl, "s-hl", ks),
            p.dot(0, ws(0), "s-main-dot"), p.dot(0, wl(0), "s-hl-dot"),
            p.dot(40, ws(40), "s-main-dot"), p.dot(40, wl(40), "s-hl-dot"),
            f'<line x1="{p.px(cross):.1f}" y1="{p.py(0):.1f}" x2="{p.px(cross):.1f}" y2="{p.py(0.215):.1f}" class="fig-mark"/>',
            f'<text x="{p.px(0) + 9:.1f}" y="{p.py(ws(0)) + 4:.1f}" class="fig-val">a = 0.9: starts at γ = {ws(0):.3f}</text>',
            f'<text x="{p.px(52):.1f}" y="{p.py(wl(52)) - 12:.1f}" class="fig-val">a = 0.99: starts at γ = {wl(0):.3f}, still {wl(40):.3f} at k = 40</text>',
            f'<text x="{p.px(40) + 6:.1f}" y="{p.py(ws(40)) - 8:.1f}" class="fig-lbl">a = 0.9 at k = 40: {ws(40):.3f}</text>',
            f'<text x="{p.px(cross) + 6:.1f}" y="{p.py(0.2) + 4:.1f}" class="fig-tick">the curves cross at k ≈ {cross:.0f}</text>']
    label = (f"Weight on the input k steps back for two normalised units. The unit with a = 0.9 starts at "
             f"{ws(0):.3f} and is at {ws(40):.3f} after 40 steps; the unit with a = 0.99 starts at {wl(0):.3f} and is "
             f"still at {wl(40):.3f} after 40 steps. The curves cross near k = {cross:.0f}.")
    cap = (f"Weight \\(\\gamma\\, a^k\\) on the input \\(k\\) steps back, with \\(\\gamma = \\sqrt{{1 - a^2}}\\). Plain line: "
           f"\\(a = 0.9\\). Coloured line: \\(a = 0.99\\). For both units the squared weights sum to 1.")
    return (f'<figure>\n<svg viewBox="0 0 680 244" role="img" aria-label="{label}">\n  ' + "\n  ".join(body)
            + f"\n</svg>\n<figcaption>{cap}</figcaption>\n</figure>")


def fig_gate() -> str:
    """Keep fraction a_t = (a^c)^r and input weight sqrt(1 - a_t^2) against the gate value r, for a^c = 0.9."""
    p = Plot(0.0, 1.0, 0.0, 1.0, boty=200.0)
    keep = lambda r: gate_keep(AC, r)
    take = lambda r: gamma(gate_keep(AC, r))
    rs = [i / 400 for i in range(0, 401)]
    marks = [0.1, 0.5, 1.0]
    body = [p.axes([0, 0.1, 0.25, 0.5, 0.75, 1.0], [0.0, 0.25, 0.5, 0.75, 1.0],
                   "gate value r (0: closed, 1: fully open)", "per step"),
            p.curve(keep, "s-hl", rs), p.curve(take, "s-main", rs)]
    for r in marks:
        body += [p.dot(r, keep(r), "s-hl-dot"), p.dot(r, take(r), "s-main-dot")]
    body += [p.dot(0, 1.0, "s-hl-dot"), p.dot(0, 0.0, "s-main-dot"),
             f'<text x="{p.px(0.56):.1f}" y="{p.py(keep(0.56)) - 10:.1f}" class="fig-val">keep fraction aₜ = 0.9ʳ</text>',
             f'<text x="{p.px(0.56):.1f}" y="{p.py(take(0.56)) + 20:.1f}" class="fig-val">input weight √(1 − aₜ²)</text>',
             f'<text x="{p.px(0.1) + 7:.1f}" y="{p.py(keep(0.1)) + 16:.1f}" class="fig-lbl">{keep(0.1):.3f}</text>',
             f'<text x="{p.px(0.1) + 7:.1f}" y="{p.py(take(0.1)) + 15:.1f}" class="fig-lbl">{take(0.1):.3f}</text>',
             f'<text x="{p.px(0.5):.1f}" y="{p.py(keep(0.5)) + 16:.1f}" class="fig-lbl" text-anchor="middle">{keep(0.5):.3f}</text>',
             f'<text x="{p.px(0.5):.1f}" y="{p.py(take(0.5)) - 9:.1f}" class="fig-lbl" text-anchor="middle">{take(0.5):.3f}</text>',
             f'<text x="{p.px(1.0) - 7:.1f}" y="{p.py(keep(1.0)) + 16:.1f}" class="fig-lbl" text-anchor="end">{keep(1.0):.1f}</text>',
             f'<text x="{p.px(1.0) - 7:.1f}" y="{p.py(take(1.0)) - 9:.1f}" class="fig-lbl" text-anchor="end">{take(1.0):.3f}</text>']
    label = (f"Against the gate value r from 0 to 1, for a to the c equal to 0.9: the keep fraction falls from 1 at r = 0 "
             f"to {keep(0.1):.3f} at r = 0.1, {keep(0.5):.3f} at r = 0.5 and 0.9 at r = 1; the input weight rises from 0 "
             f"at r = 0 to {take(0.1):.3f} at r = 0.1, {take(0.5):.3f} at r = 0.5 and {take(1.0):.3f} at r = 1.")
    cap = ("One step of the gated unit as a function of the gate value \\(r\\), for \\(a^c = 0.9\\). Coloured line: the keep "
           "fraction \\(a_t = 0.9^{r}\\). Plain line: the input weight \\(\\sqrt{1 - a_t^2}\\). At \\(r = 0\\) the state is held "
           "and the input ignored; at \\(r = 1\\) the unit is the one of Part 2 with \\(a = 0.9\\).")
    return (f'<figure>\n<svg viewBox="0 0 680 244" role="img" aria-label="{label}">\n  ' + "\n  ".join(body)
            + f"\n</svg>\n<figcaption>{cap}</figcaption>\n</figure>")


def fig_scales() -> str:
    """Measured scale of the normalised unit's state for three kinds of input and three keep fractions."""
    sim = json.loads(VERIFIED.read_text(encoding="utf-8"))["simulation"]
    avals = [A_SHORT, A_LONG, A_VERY]
    p = Plot(-0.35, 2.75, 0.5, 64.0, boty=200.0, ylog=True)
    series = [("white", "s-ref", "s-ref-dot", "white noise"),
              ("ar1", "s-main", "s-main-dot", f"autoregressive, {RHO}ᵏ at lag k"),
              ("const", "s-hl", "s-hl-dot", "constant 1")]
    body = [p.axes([0, 1, 2], [0.5, 1, 2, 4, 8, 16, 32, 64], "keep fraction a of the unit",
                   "scale of the state (logarithmic axis)", xfmt=lambda v: f"a = {avals[int(v)]:g}")]
    for name, cls, dcls, text in series:
        vals = [sim[str(a)][name] for a in avals]
        body.append(f'<polyline points="{" ".join(p.pt(i, v) for i, v in enumerate(vals))}" class="{cls}"/>')
        for i, v in enumerate(vals):
            body.append(p.dot(i, v, dcls))
            dy = 16 if name == "white" or (name == "ar1" and i == 0) else -9
            body.append(f'<text x="{p.px(i):.1f}" y="{p.py(v) + dy:.1f}" class="fig-lbl" text-anchor="middle">{v:.2f}</text>')
        body.append(f'<text x="{p.px(2) + 12:.1f}" y="{p.py(vals[2]) + 4:.1f}" class="fig-val">{text}</text>')
    # closed forms, checked against the measured values by the numbers script
    for i, a in enumerate(avals):
        assert abs(sim[str(a)]["const"] - level_const(a, gamma(a))) < 1e-6
        assert abs(sim[str(a)]["ar1"] - math.sqrt(var_ar1(a, gamma(a), RHO))) / sim[str(a)]["ar1"] < 0.04
    m = {a: sim[str(a)] for a in avals}
    label = ("Measured scale of the state of the normalised unit for keep fractions 0.9, 0.99 and 0.999. White-noise input: "
             f"standard deviation {m[A_SHORT]['white']:.2f}, {m[A_LONG]['white']:.2f}, {m[A_VERY]['white']:.2f}. Unit-variance "
             f"first-order autoregressive input with autocorrelation {RHO} to the power k at lag k: {m[A_SHORT]['ar1']:.2f}, {m[A_LONG]['ar1']:.2f}, {m[A_VERY]['ar1']:.2f}. "
             f"Constant input 1: level {m[A_SHORT]['const']:.2f}, {m[A_LONG]['const']:.2f}, {m[A_VERY]['const']:.2f}.")
    cap = (f"Measured on {sim['n']:,} steps of \\(h_t = a\\, h_{{t-1}} + \\sqrt{{1 - a^2}}\\; x_t\\). Dashed: white noise "
           f"(standard deviation of \\(h\\)). Plain line: a unit-variance first-order autoregressive input, autocorrelation \\({RHO}^k\\) at lag \\(k\\) (standard deviation). "
           "Coloured line: the constant input 1 (the level \\(h\\) settles at). The vertical axis is logarithmic.")
    return (f'<figure>\n<svg viewBox="0 0 680 244" role="img" aria-label="{label}">\n  ' + "\n  ".join(body)
            + f"\n</svg>\n<figcaption>{cap}</figcaption>\n</figure>")


FIGS = {"weights": fig_weights, "gate": fig_gate, "scales": fig_scales}


def inject(page: Path) -> None:
    text = page.read_text(encoding="utf-8")
    for name, fn in FIGS.items():
        pat = re.compile(rf"<!--FIG:{name}-->.*?<!--ENDFIG:{name}-->", re.DOTALL)
        if not pat.search(text):
            raise RuntimeError(f"missing markers <!--FIG:{name}--> ... <!--ENDFIG:{name}--> in {page}")
        rep = f"<!--FIG:{name}-->\n{fn()}\n<!--ENDFIG:{name}-->"
        text = pat.sub(lambda _m: rep, text)
    page.write_text(text, encoding="utf-8")
    print(f"injected {len(FIGS)} figures into {page}")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--inject":
        inject(Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_PAGE)
    else:
        for name, fn in FIGS.items():
            print(f"<!-- {name} -->")
            print(fn())
