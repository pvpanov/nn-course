#!/usr/bin/env python3
"""Figures for the stateful-nets S1 page: every number is computed here, then drawn as inline SVG.

    python make_figures.py --inject ../page/stateful-nets.html   # replace <!--FIG:name-->...<!--/FIG:name-->
    python make_figures.py --held ../page/held                    # write held fragments, for inspection only
    python make_figures.py --reveal ../page/stateful-nets.html lab-results   # show one at its <!--HELD:name--> marker
    python make_figures.py --numbers                              # print the numbers the figures carry

Stdlib only. Colours and fonts come from the page's CSS classes (fig-*), so the figures follow light and dark.
Held figures answer a question on the page (lab-results: L1; c1-cobweb: C1; x1-memory: X1). Reveal one only after
the owner's answer to that question is in, then republish.
"""
from __future__ import annotations

import csv
import math
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MINUS = "−"
TIMES = "×"
SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def f(v: float) -> str:
    return f"{v:.1f}".rstrip("0").rstrip(".")


def num(v: float, nd: int = 3) -> str:
    return f"{v:.{nd}f}".replace("-", MINUS)


def sci(v: float, nd: int = 1) -> str:
    """1.4e-3 -> 1.4 x 10^-3 with real superscripts."""
    if v == 0:
        return "0"
    e = math.floor(math.log10(abs(v)))
    m = v / 10 ** e
    if round(abs(m), nd) >= 10:
        m, e = m / 10, e + 1
    return f"{m:.{nd}f}".replace("-", MINUS) + TIMES + "10" + str(e).translate(SUP)


def p10(e: int) -> str:
    return "1" if e == 0 else "10" + str(e).translate(SUP)


def text(x, y, s, cls="fig-lbl", anchor="start", extra=""):
    return f'<text x="{f(x)}" y="{f(y)}" class="{cls}" text-anchor="{anchor}"{extra}>{s}</text>'


def sub(base: str, s: str) -> str:
    return f'{base}<tspan dy="4" font-size="9">{s}</tspan><tspan dy="-4" font-size="9"> </tspan>'


def svg(w, h, label, body, defs=""):
    return (f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{label}">'
            + (f"<defs>{defs}</defs>" if defs else "") + "".join(body) + "</svg>")


def marker(mid: str, cls: str) -> str:
    return (f'<marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M0,1 L10,5 L0,9 z" class="{cls}"/></marker>')


class Ax:
    def __init__(self, x0, y0, x1, y1, xlim, ylim, ylog=False):
        self.x0, self.y0, self.x1, self.y1, self.xlim, self.ylog = x0, y0, x1, y1, xlim, ylog
        self.ylim = (math.log10(ylim[0]), math.log10(ylim[1])) if ylog else ylim

    def X(self, v):
        return self.x0 + (v - self.xlim[0]) / (self.xlim[1] - self.xlim[0]) * (self.x1 - self.x0)

    def Y(self, v):
        v = math.log10(v) if self.ylog else v
        return self.y1 - (v - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * (self.y1 - self.y0)

    def frame(self, xticks, yticks, xlabel="", ylabel="", zero=None):
        out = []
        for v, lab in yticks:
            y = self.Y(v)
            out.append(f'<line x1="{f(self.x0)}" y1="{f(y)}" x2="{f(self.x1)}" y2="{f(y)}" class="fig-grid"/>')
            out.append(text(self.x0 - 6, y + 4, lab, anchor="end"))
        base = self.y1 if zero is None else self.Y(zero)
        out.append(f'<line x1="{f(self.x0)}" y1="{f(base)}" x2="{f(self.x1)}" y2="{f(base)}" class="fig-ax"/>')
        for v, lab in xticks:
            x = self.X(v)
            out.append(f'<line x1="{f(x)}" y1="{f(self.y1)}" x2="{f(x)}" y2="{f(self.y1 + 4)}" class="fig-ax"/>')
            out.append(text(x, self.y1 + 17, lab, anchor="middle"))
        if xlabel:
            out.append(text((self.x0 + self.x1) / 2, self.y1 + 34, xlabel, anchor="middle"))
        if ylabel:
            out.append(text(self.x0 - 40, self.y0 - 10, ylabel))
        return out

    def line(self, pts, cls):
        d = " ".join(f"{f(self.X(x))},{f(self.Y(y))}" for x, y in pts)
        return f'<polyline points="{d}" class="{cls}" fill="none"/>'

    def dot(self, x, y, cls, r=4):
        return f'<circle cx="{f(self.X(x))}" cy="{f(self.Y(y))}" r="{r}" class="{cls}"/>'


# ---------------------------------------------------------------- numbers
def e1_path(w=0.9, n=40):
    h = [math.tanh(1.0)]
    for _ in range(n):
        h.append(math.tanh(w * h[-1]))
    return h


def numbers() -> dict:
    h = e1_path()
    r2h = math.tanh(0.5)
    r2y = 2 * r2h
    r2d = r2y - 0.3
    n = {
        "h0": h[0], "h1": h[1], "h5": h[5], "h20": h[20], "h40": h[40],
        "y_no": 0.1, "y0": 0.1 - 0.4 * h[0], "y1": 0.1 - 0.4 * h[1], "y40": 0.1 - 0.4 * h[40],
        "p20": 0.72 ** 20, "p40": 0.72 ** 40, "p60": 0.72 ** 60, "g40": 1.1 ** 40, "g60": 1.1 ** 60,
        "gT": -0.2, "g_T20": -0.2 * 0.72 ** 20, "g_T40": -0.2 * 0.72 ** 40,
        "u_local": (1 - h[0] ** 2) * 4, "u_contrib": -0.2 * 0.72 ** 40 * (1 - h[0] ** 2) * 4,
        "slope045": 1 - 0.45 ** 2, "slope_shock": 1 - h[0] ** 2,
        "r1_1": 0.6 * math.tanh(1), "r1_2": 0.6 * math.tanh(2),
        "r2_h": r2h, "r2_y": r2y, "r2_delta": r2d, "r2_L": 0.5 * r2d ** 2, "r2_slope": 1 - r2h ** 2,
        "r2_dv": r2d * r2h, "r2_dw": r2d * 2 * (1 - r2h ** 2), "r2_slope_a2": 1 - math.tanh(2) ** 2,
        "P2_a": 0.72 ** 2, "P2_b": 0.45 ** 2, "P40_a": 0.72 ** 40, "P40_b": 0.45 ** 40,
        "ewma_094_40": 0.94 ** 40,
    }
    return n


# ---------------------------------------------------------------- figures
def fig_e1_histories():
    rng = random.Random(7)
    quiet = [max(-1.2, min(1.2, rng.gauss(0, 0.55))) for _ in range(61)]
    W, H, x0, x1, sc = 600, 200, 78, 580, 9.0
    step = (x1 - x0) / 60
    out = []
    xT = x0 + 60 * step
    out.append(f'<rect x="{f(xT - 7)}" y="34" width="14" height="136" rx="3" class="fig-hl-box"/>')
    out.append(text(xT + 6, 26, "day T: same inputs", cls="fig-ink", anchor="end"))
    for row, (base, name, shock) in enumerate(((84, "Name A", True), (150, "Name B", False))):
        out.append(f'<line x1="{x0 - 4}" y1="{base}" x2="{x1 + 4}" y2="{base}" class="fig-ax"/>')
        out.append(text(8, base - 4, name, cls="fig-ink"))
        out.append(text(8, base + 11, "scaled return"))
        for i, r in enumerate(quiet):
            v, cls = r, "fig-bar"
            if shock and i == 20:
                v, cls = 4.0, "fig-f2"
            x = x0 + i * step
            y, hh = (base - v * sc, v * sc) if v >= 0 else (base, -v * sc)
            out.append(f'<rect x="{f(x - 2.5)}" y="{f(y)}" width="5" height="{f(max(hh, 0.8))}" class="{cls}"/>')
        if shock:
            out.append(text(x0 + 20 * step + 8, base - 30, f"+4σ day, 40 days ago", cls="fig-ink"))
        else:
            out.append(text(x0 + 20 * step + 8, base - 16, "no shock"))
    for k, lab in ((0, "T" + MINUS + "60"), (20, "T" + MINUS + "40"), (40, "T" + MINUS + "20"), (60, "T")):
        out.append(text(x0 + k * step, 190, lab, anchor="middle"))
    return svg(W, H, "Two return histories that are identical except for one four-sigma day forty days ago", out)


def fig_e1_trace():
    h = e1_path()
    days = [-3, -2, -1] + list(range(41))
    hs = [0.0, 0.0, 0.0] + h
    ys = [0.1 - 0.4 * v for v in hs]
    W, H = 600, 250
    out = []
    a = Ax(52, 36, 288, 196, (-3, 40), (0, 0.8))
    out += a.frame([(0, "shock"), (10, "10"), (20, "20"), (30, "30"), (40, "40")],
                   [(0, "0"), (0.2, "0.2"), (0.4, "0.4"), (0.6, "0.6"), (0.8, "0.8")],
                   xlabel="quiet days after the shock", ylabel="state h")
    out.append(a.line(list(zip(days, hs)), "fig-s1"))
    for d, lab, dx, dy in ((0, num(h[0]), 8, 2), (1, num(h[1]), 9, 6), (40, num(h[40]), -4, -9)):
        out.append(a.dot(d, h[d], "fig-d1"))
        out.append(text(a.X(d) + dx, a.Y(h[d]) + dy, lab, cls="fig-ink", anchor="end" if dx < 0 else "start"))
    b = Ax(362, 36, 588, 196, (-3, 40), (-0.25, 0.15))
    out += b.frame([(0, "shock"), (10, "10"), (20, "20"), (30, "30"), (40, "40")],
                   [(-0.2, MINUS + "0.2"), (-0.1, MINUS + "0.1"), (0, "0"), (0.1, "0.1")],
                   xlabel="quiet days after the shock", ylabel="forecast 0.1 " + MINUS + " 0.4h")
    out.append(f'<line x1="{f(b.x0)}" y1="{f(b.Y(0.1))}" x2="{f(b.x1)}" y2="{f(b.Y(0.1))}" class="fig-ref"/>')
    out.append(text(b.x1, b.Y(0.1) - 6, "no shock: 0.1", anchor="end"))
    out.append(b.line(list(zip(days, ys)), "fig-s1"))
    for d, dx, dy in ((0, 8, 6), (1, 10, 2), (40, -4, 16)):
        v = 0.1 - 0.4 * h[d]
        out.append(b.dot(d, v, "fig-d1"))
        out.append(text(b.X(d) + dx, b.Y(v) + dy, num(v), cls="fig-ink", anchor="end" if dx < 0 else "start"))
    return svg(W, H, "State and forecast of the one-unit cell after a four-sigma day: written at 0.762, faded to "
               "0.007 after forty quiet days", out)


def fig_e1_unrolled():
    W, H = 620, 214
    cells = [(120, "T" + MINUS + "40", True), (232, "T" + MINUS + "39", False), (440, "T" + MINUS + "1", False),
             (550, "T", False)]
    out, y, bw, bh = [], 92, 66, 40
    defs = marker("arr-ink", "fig-arrow") + marker("arr-hl", "fig-arrow-hl")
    out.append(text(34, y + 4, sub("h", "T" + MINUS + "41"), cls="fig-ink", anchor="middle"))
    out.append(text(34, y + 22, "= 0", anchor="middle"))
    prev = 56
    for cx, lab, shock in cells:
        if cx == 440:
            out.append(text(336, y + 4, "37 more days", anchor="middle"))
            out.append(f'<line x1="{232 + bw / 2}" y1="{y}" x2="{292}" y2="{y}" class="fig-edge" marker-end="url(#arr-ink)"/>')
            prev = 378
        out.append(f'<line x1="{prev}" y1="{y}" x2="{cx - bw / 2 - 2}" y2="{y}" class="fig-edge" marker-end="url(#arr-ink)"/>')
        out.append(text((prev + cx - bw / 2) / 2, y - 8, "W", cls="fig-ink", anchor="middle"))
        out.append(f'<rect x="{cx - bw / 2}" y="{y - bh / 2}" width="{bw}" height="{bh}" rx="6" '
                   f'class="{"fig-node-hl" if shock else "fig-node"}"/>')
        out.append(text(cx, y - 2, "tanh", cls="fig-ink", anchor="middle"))
        out.append(text(cx, y + 13, sub("h", lab), anchor="middle"))
        out.append(f'<line x1="{cx}" y1="{y + 62}" x2="{cx}" y2="{y + bh / 2 + 2}" class="fig-edge" marker-end="url(#arr-ink)"/>')
        out.append(text(cx + 6, y + 46, "U", cls="fig-ink"))
        out.append(text(cx, y + 78, sub("x", lab), cls="fig-ink", anchor="middle"))
        if shock:
            out.append(text(cx, y + 96, "+4σ day", anchor="middle"))
        prev = cx + bw / 2
    out.append(f'<line x1="{550}" y1="{y - bh / 2}" x2="{550}" y2="{y - 52}" class="fig-edge" marker-end="url(#arr-ink)"/>')
    out.append(text(558, y - 32, "v", cls="fig-ink"))
    out.append(text(550, y - 60, sub("ŷ", "T") + " = vᵀh + c", cls="fig-ink", anchor="middle"))
    out.append(f'<path d="M{120 - bw / 2},{y - 34} v-8 H{440 + bw / 2} v8" class="fig-brace"/>')
    out.append(text(280, y - 50, "the same W, U, b at every step: 40 updates between shock and forecast",
                    anchor="middle"))
    return svg(W, H, "The recurrence unrolled over the window: one cell per day with shared weights, forty "
               "updates between the shock day and the forecast", out, defs)


def fig_e2_chain():
    n = numbers()
    W, H = 640, 262
    defs = marker("arr-ink2", "fig-arrow") + marker("arr-hl2", "fig-arrow-hl")
    dh = "∂L/∂"
    nodes = [(60, sub("h", "T" + MINUS + "40"), sci(n["g_T40"]), dh + sub("h", "T" + MINUS + "40")),
             (230, sub("h", "T" + MINUS + "20"), sci(n["g_T20"]), dh + sub("h", "T" + MINUS + "20")),
             (400, sub("h", "T"), num(n["gT"], 1), dh + sub("h", "T") + " = δv"),
             (500, sub("ŷ", "T"), "δ = 0.5", dh + sub("ŷ", "T")), (590, "L", "", "")]
    out, y = [], 62
    for i, (x, lab, g, name) in enumerate(nodes):
        out.append(f'<rect x="{x - 34}" y="{y - 18}" width="68" height="36" rx="6" '
                   f'class="{"fig-node-hl" if i == 0 else "fig-node"}"/>')
        out.append(text(x, y + 5, lab, cls="fig-ink", anchor="middle"))
        if g:
            out.append(f'<line x1="{x}" y1="{y + 20}" x2="{x}" y2="{y + 58}" class="fig-ghost"/>')
            out.append(text(x, y + 74, g, cls="fig-ink", anchor="middle"))
            out.append(text(x, y + 91, name, anchor="middle"))
    out.append(text(60, y - 28, "shock day", anchor="middle"))
    for (xa, xb) in ((60, 230), (230, 400)):
        out.append(f'<line x1="{xa + 36}" y1="{y - 6}" x2="{xb - 38}" y2="{y - 6}" class="fig-edge" marker-end="url(#arr-ink2)"/>')
        out.append(text((xa + xb) / 2, y - 13, "20 days", anchor="middle"))
        out.append(f'<line x1="{xb - 36}" y1="{y + 8}" x2="{xa + 38}" y2="{y + 8}" class="fig-edge-hl" marker-end="url(#arr-hl2)"/>')
        out.append(text((xa + xb) / 2 + 6, y + 40, TIMES + " 0.72²⁰ ≈ " + sci(n["p20"]), cls="fig-ink", anchor="start",
                        extra=' dx="-52"'))
    for (xa, xb, lab) in ((400, 500, TIMES + " v"), (500, 590, TIMES + " δ")):
        out.append(f'<line x1="{xa + 36}" y1="{y - 6}" x2="{xb - 38}" y2="{y - 6}" class="fig-edge" marker-end="url(#arr-ink2)"/>')
        out.append(f'<line x1="{xb - 36}" y1="{y + 8}" x2="{xa + 38}" y2="{y + 8}" class="fig-edge-hl" marker-end="url(#arr-hl2)"/>')
        out.append(text((xa + xb) / 2 + 6, y + 40, lab, cls="fig-ink", anchor="start", extra=' dx="-14"'))
    # each day's term of dL/du = g_t (1 - h_t^2) r_t. Ordinary days: r = 1 and the day's other inputs q_t hold the
    # state near 0.45 (slope 0.8); r = 1 alone cannot sustain that slope in E1's cell (Astra, 2026-11-14).
    terms = [(60, TIMES + " 0.42 " + TIMES + " 4", sci(n["u_contrib"]), "shock-day term"),
             (230, TIMES + " 0.8 " + TIMES + " 1", sci(n["g_T20"] * 0.8), "day T" + MINUS + "20 term"),
             (400, TIMES + " 0.8 " + TIMES + " 1", num(n["gT"] * 0.8, 2), "day T term")]
    for x, loc, val, name in terms:
        out.append(f'<line x1="{x}" y1="{y + 97}" x2="{x}" y2="{y + 106}" class="fig-ghost"/>')
        out.append(text(x, y + 120, loc, anchor="middle"))
        out.append(text(x, y + 138, val, cls="fig-ink", anchor="middle"))
        out.append(text(x, y + 154, name, anchor="middle"))
    out.append(f'<path d="M60,{y + 160} v8 H400 v-8" class="fig-brace"/>')
    out.append(text(230, y + 186, "∂L/∂u = sum over days of  ∂L/∂h " + TIMES + " (1 " + MINUS + " h²) " + TIMES + " r",
                    cls="fig-ink", anchor="middle"))
    return svg(W, H, "Backward pass through the unrolled cell: the gradient at the final state, minus 0.2, is "
               "multiplied by 0.72 per day and arrives at the shock day as about minus four times ten to the minus "
               "seven; each day then contributes one term to the gradient of the write weight, and the shock-day "
               "term is far smaller than the recent ones", out, defs)


def fig_e2_decay():
    n = numbers()
    W, H = 600, 290
    a = Ax(64, 30, 424, 236, (0, 60), (1e-11, 1e3), ylog=True)
    out = a.frame([(0, "0"), (20, "20"), (40, "40"), (60, "60")],
                  [(10.0 ** e, p10(e)) for e in (-9, -6, -3, 0, 3)],
                  xlabel="k = days between the old state and the forecast",
                  ylabel="product of k per-day factors (log scale)")
    out.append(f'<line x1="{f(a.x0)}" y1="{f(a.Y(1))}" x2="{f(a.x1)}" y2="{f(a.Y(1))}" class="fig-ref"/>')
    ks = list(range(61))
    out.append(a.line([(k, 0.72 ** k) for k in ks], "fig-s1"))
    out.append(a.line([(k, 1.1 ** k) for k in ks], "fig-s2"))
    for k, key in ((20, "p20"), (40, "p40")):
        out.append(a.dot(k, n[key], "fig-d1"))
        out.append(text(a.X(k) + 8, a.Y(n[key]) - 6, sci(n[key]), cls="fig-ink"))
    out.append(a.dot(60, n["p60"], "fig-d1"))
    out.append(text(a.X(60) - 8, a.Y(n["p60"]) + 21, sci(n["p60"]), cls="fig-ink", anchor="end"))
    for k, key in ((40, "g40"), (60, "g60")):
        out.append(a.dot(k, n[key], "fig-d2"))
        out.append(text(a.X(k) - 6, a.Y(n[key]) - 9, f"{n[key]:.0f}", cls="fig-ink", anchor="end"))
    out.append(f'<line x1="438" y1="{f(a.Y(n["p60"]))}" x2="454" y2="{f(a.Y(n["p60"]))}" class="fig-s1"/>')
    out.append(text(460, a.Y(n["p60"]) + 4, "0.72 per day", cls="fig-ink"))
    out.append(text(460, a.Y(n["p60"]) + 19, "(w = 0.9, slope 0.8)"))
    out.append(f'<line x1="438" y1="{f(a.Y(n["g60"]))}" x2="454" y2="{f(a.Y(n["g60"]))}" class="fig-s2"/>')
    out.append(text(460, a.Y(n["g60"]) + 4, "1.1 per day", cls="fig-ink"))
    out.append(text(460, a.Y(n["g60"]) + 19, "(hypothetical)"))
    out.append(text(438, a.Y(1) + 4, "1: unchanged"))
    return svg(W, H, "Product of k per-day factors on a log scale: 0.72 per day falls to two millionths by day "
               "forty, 1.1 per day grows to 45", out)


def fig_slope(points, label):
    """1 - h^2 against the state h; points = [(h, text, dx, dy, anchor)]."""
    W, H = 560, 236
    a = Ax(56, 30, 540, 186, (-1, 1), (0, 1))
    out = a.frame([(-1, MINUS + "1"), (-0.5, MINUS + "0.5"), (0, "0"), (0.5, "0.5"), (1, "1")],
                  [(0, "0"), (0.25, "0.25"), (0.5, "0.5"), (0.75, "0.75"), (1, "1")],
                  xlabel="state h = tanh(input)", ylabel="tanh slope 1 " + MINUS + " h²")
    out.append(a.line([(i / 100, 1 - (i / 100) ** 2) for i in range(-100, 101)], "fig-s1"))
    for h, lab, dx, dy, anchor in points:
        out.append(a.dot(h, 1 - h * h, "fig-d1"))
        out.append(text(a.X(h) + dx, a.Y(1 - h * h) + dy, lab, cls="fig-ink", anchor=anchor))
    return svg(W, H, label, out)


def fig_e2_slope():
    n = numbers()
    return fig_slope([(0.45, "ordinary days: " + num(n["slope045"], 2), 10, -4, "start"),
                      (-0.45, "h ≈ " + MINUS + "0.45: same slope", -10, -4, "end"),
                      (n["h0"], "shock day, h = 0.762: " + num(n["slope_shock"], 2), -10, 18, "end"),
                      (0.0, "h = 0: slope 1", 0, -10, "middle")],
                     "The tanh slope one minus h squared against the state: 0.8 at h of 0.45, 0.42 at the shock-day "
                     "state 0.762, near zero when saturated")


def fig_r2_slope():
    n = numbers()
    return fig_slope([(n["r2_h"], "a = 0.5, h = 0.462: " + num(n["r2_slope"]), 10, -4, "start"),
                      (math.tanh(2), "a = 2, h = 0.964: " + num(n["r2_slope_a2"]), -38, -2, "end")],
                     "The tanh slope against the hidden value: 0.786 at input 0.5, 0.071 at input 2")


def fig_r1_bend():
    n = numbers()
    W, H = 560, 256
    a = Ax(56, 30, 540, 206, (0, 2.4), (0, 1.0))
    out = a.frame([(0, "0"), (1, "1"), (2, "2")], [(0, "0"), (0.25, "0.25"), (0.5, "0.5"), (0.75, "0.75"), (1, "1")],
                  xlabel="vol spread s (standardised)", ylabel="forecast (normalised return)")
    out.append(a.line([(0, 0), (2.4, 2.4 * n["r1_1"])], "fig-s2 fig-dash"))
    out.append(a.line([(i / 50, 0.6 * math.tanh(i / 50)) for i in range(0, 121)], "fig-s1"))
    for s in (0, 1, 2):
        out.append(a.dot(s, 0.6 * math.tanh(s), "fig-d1"))
    out.append(a.dot(2, 2 * n["r1_1"], "fig-d2"))
    out.append(text(a.X(1) + 8, a.Y(n["r1_1"]) + 16, "s = 1: " + num(n["r1_1"]), cls="fig-ink"))
    out.append(text(a.X(2), a.Y(n["r1_2"]) + 23, "s = 2: " + num(n["r1_2"]), cls="fig-ink", anchor="middle"))
    out.append(text(a.X(2) - 8, a.Y(2 * n["r1_1"]) - 8, "linear: " + num(2 * n["r1_1"]), cls="fig-ink", anchor="end"))
    out.append(text(a.X(0.5), a.Y(0.6 * math.tanh(0.5)) - 12, "+" + num(n["r1_1"]), cls="fig-ink", anchor="end"))
    out.append(text(a.X(1.5), a.Y(0.6 * math.tanh(1.5)) + 20, "+" + num(n["r1_2"] - n["r1_1"]), cls="fig-ink",
                    anchor="middle"))
    out.append(text(a.X(2.4), a.Y(0.6 * math.tanh(2.4)) - 9, "0.6 tanh(s)", cls="fig-ink", anchor="end"))
    return svg(W, H, "Forecast from one tanh unit against the spread: the first unit of spread adds 0.457, the "
               "second 0.121, while a linear model adds 0.457 each time", out)


def fig_r2_graph():
    n = numbers()
    W, H = 620, 196
    defs = marker("arr-ink3", "fig-arrow") + marker("arr-hl3", "fig-arrow-hl")
    nodes = [(50, "w = 0.5"), (180, "a = 0.5"), (310, "h = " + num(n["r2_h"])), (440, "ŷ = " + num(n["r2_y"])),
             (570, "L = " + num(n["r2_L"]))]
    fwd = ["× x = 1", "tanh", "× v = 2", "½(ŷ − 0.3)²"]
    bwd = ["∂a/∂w = x = 1", "1 − h² = " + num(n["r2_slope"]), "v = 2",
           "δ = " + num(n["r2_delta"])]
    out, y = [], 66
    for x, lab in nodes:
        out.append(f'<rect x="{x - 44}" y="{y - 18}" width="88" height="36" rx="6" class="fig-node"/>')
        out.append(text(x, y + 5, lab, cls="fig-ink", anchor="middle"))
    for i in range(4):
        xa, xb = nodes[i][0], nodes[i + 1][0]
        out.append(f'<line x1="{xa + 46}" y1="{y - 6}" x2="{xb - 48}" y2="{y - 6}" class="fig-edge" marker-end="url(#arr-ink3)"/>')
        out.append(text((xa + xb) / 2, y - 30, fwd[i], anchor="middle"))
        out.append(f'<line x1="{xb - 46}" y1="{y + 8}" x2="{xa + 48}" y2="{y + 8}" class="fig-edge-hl" marker-end="url(#arr-hl3)"/>')
        out.append(text((xa + xb) / 2, y + 44, bwd[i], cls="fig-ink", anchor="middle"))
    out.append(text(310, y + 84, "∂L/∂w = " + num(n["r2_delta"]) + " × 2 × " + num(n["r2_slope"])
                    + " × 1 = " + num(n["r2_dw"]), cls="fig-ink", anchor="middle"))
    out.append(text(310, y + 104, "upper arrows: forward pass; lower arrows: local derivatives, multiplied backwards",
                    anchor="middle"))
    return svg(W, H, "Forward values and backward local derivatives of the one-unit net: the gradient for w is the "
               "product 0.624 times 2 times 0.786 times 1, about 0.982", out, defs)


def fig_e2b_ellipse():
    n = numbers()
    W, H, R = 650, 220, 72
    defs = marker("arr-ink4", "fig-arrow")
    out = []
    cx, cy = 120, 104
    out.append(f'<circle cx="{cx}" cy="{cy}" r="{R}" class="fig-shape"/>')
    out.append(f'<line x1="{cx}" y1="{cy}" x2="{cx + R}" y2="{cy}" class="fig-edge"/>')
    out.append(text(cx + R / 2, cy - 6, "1", cls="fig-ink", anchor="middle"))
    out.append(text(cx, cy + R + 22, "unit directions of a small change in " + sub("h", "T" + MINUS + "2"),
                    anchor="middle"))
    out.append(f'<line x1="{cx + R + 22}" y1="{cy}" x2="{300}" y2="{cy}" class="fig-edge" marker-end="url(#arr-ink4)"/>')
    out.append(text(257, cy - 10, sub("P", "2") + " = " + sub("J", "T") + sub("J", "T" + MINUS + "1"), cls="fig-ink",
                    anchor="middle"))
    ex, a_, b_ = 396, n["P2_a"] * R, n["P2_b"] * R
    out.append(f'<circle cx="{ex}" cy="{cy}" r="{R}" class="fig-ghost"/>')
    out.append(f'<ellipse cx="{ex}" cy="{cy}" rx="{f(a_)}" ry="{f(b_)}" class="fig-shape-hl"/>')
    out.append(f'<line x1="{ex}" y1="{cy}" x2="{f(ex + a_)}" y2="{cy}" class="fig-edge-hl"/>')
    out.append(text(ex + a_ + 8, cy + 4, "longest semi-axis " + num(n["P2_a"], 2) + " = ‖" + "P₂‖₂",
                    cls="fig-ink"))
    out.append(text(ex + a_ + 8, cy + 20, "shortest semi-axis " + num(n["P2_b"], 2)))
    out.append(text(ex, cy + R + 22, "the same directions two days later, at " + sub("h", "T"), anchor="middle"))
    return svg(W, H, "A unit circle of small changes to the state two days back is mapped by the Jacobian product to "
               "an ellipse with longest semi-axis 0.52, which is the spectral norm", out, defs)


def fig_x1_model(revealed=False):
    n = numbers()
    W, H = 620, 214
    defs = marker("arr-ink5", "fig-arrow") + marker("arr-hl5", "fig-arrow-hl")
    out = []
    for y, name, hl in ((62, "h", False), (150, "m", True)):
        xs = [(70, "T" + MINUS + "40"), (190, "T" + MINUS + "39"), (400, "T")]
        for i, (x, lab) in enumerate(xs):
            out.append(f'<rect x="{x - 36}" y="{y - 17}" width="72" height="34" rx="6" '
                       f'class="{"fig-node-hl" if hl else "fig-node"}"/>')
            out.append(text(x, y + 5, sub(name, lab), cls="fig-ink", anchor="middle"))
        cls, mk = ("fig-edge-hl", "arr-hl5") if hl else ("fig-edge", "arr-ink5")
        out.append(f'<line x1="108" y1="{y}" x2="152" y2="{y}" class="{cls}" marker-end="url(#{mk})"/>')
        out.append(f'<line x1="228" y1="{y}" x2="270" y2="{y}" class="{cls}" marker-end="url(#{mk})"/>')
        out.append(text(295, y + 4, "⋯", cls="fig-ink", anchor="middle"))
        out.append(f'<line x1="320" y1="{y}" x2="362" y2="{y}" class="{cls}" marker-end="url(#{mk})"/>')
    out.append(text(235, 30, "E2's illustration, through W and tanh: small change " + TIMES + " 0.72 per day, " + sci(n["p40"]) + " after 40",
                    anchor="middle"))
    if revealed:
        for x, lab in ((130, "T" + MINUS + "39"), (249, "T" + MINUS + "38"), (341, "T")):
            out.append(text(x, 136, TIMES + " " + sub("f", lab), cls="fig-ink", anchor="middle"))
        out.append(text(235, 190, sub("m", "t") + " = " + sub("f", "t") + sub("m", "t" + MINUS + "1") + " + (1 "
                        + MINUS + " " + sub("f", "t") + ") q(" + sub("x", "t") + "): the keep-factor " + sub("f", "t")
                        + " is the per-day sensitivity", cls="fig-ink", anchor="middle"))
        out.append(text(235, 207, "fixed f = 0.97: 0.97⁴⁰ ≈ " + num(0.97 ** 40, 2) + " after 40 days; f = 0.5: "
                        + sci(0.5 ** 40), anchor="middle"))
    else:
        out.append(text(130, 132, "?", cls="fig-q", anchor="middle"))
        out.append(text(249, 132, "?", cls="fig-q", anchor="middle"))
        out.append(text(341, 132, "?", cls="fig-q", anchor="middle"))
        out.append(text(235, 192, "your update: per-day sensitivity close to 1, and replaceable", cls="fig-ink",
                        anchor="middle"))
    out.append(f'<line x1="438" y1="62" x2="508" y2="98" class="fig-edge" marker-end="url(#arr-ink5)"/>')
    out.append(f'<line x1="438" y1="150" x2="508" y2="114" class="fig-edge-hl" marker-end="url(#arr-hl5)"/>')
    out.append(text(468, 70, "v", cls="fig-ink"))
    out.append(text(468, 150, "a", cls="fig-ink"))
    out.append(f'<rect x="512" y="88" width="96" height="36" rx="6" class="fig-node"/>')
    out.append(text(560, 111, sub("ŷ", "T"), cls="fig-ink", anchor="middle"))
    if revealed:
        return svg(W, H + 6, "The gated memory path: each day multiplies the stored value by a keep-factor f, so the "
                   "sensitivity over forty days is the product of the keep-factors, 0.30 for a fixed 0.97",
                   out, defs.replace("arr-ink5", "arr-ink6").replace("arr-hl5", "arr-hl6")).replace(
                       "#arr-ink5", "#arr-ink6").replace("#arr-hl5", "#arr-hl6")
    return svg(W, H, "The model for the exit question: the hidden-state path multiplies a small change by 0.72 per day; a "
               "second memory path with an update you design also feeds the forecast", out, defs)


def fig_c1_cobweb():
    """Quiet-day map h -> tanh(w h) for w = 0.9 and w = 1.5, with the 45-degree line and both paths from 0.762."""
    W, H = 600, 330
    a = Ax(60, 26, 380, 286, (0, 1), (0, 1))
    tk = [(v / 4, f"{v / 4:g}") for v in range(5)]
    out = a.frame(tk, tk, xlabel="state today, h", ylabel="state tomorrow, tanh(w·h)")
    out.append(f'<line x1="{f(a.X(0))}" y1="{f(a.Y(0))}" x2="{f(a.X(1))}" y2="{f(a.Y(1))}" class="fig-ref"/>')
    xs = [i / 100 for i in range(101)]
    out.append(a.line([(x, math.tanh(0.9 * x)) for x in xs], "fig-s1"))
    out.append(a.line([(x, math.tanh(1.5 * x)) for x in xs], "fig-s2"))
    h, pts = math.tanh(1.0), []
    for _ in range(7):
        nxt = math.tanh(0.9 * h)
        pts += [(h, h), (h, nxt)]
        h = nxt
    pts.append((h, h))
    out.append(a.line(pts, "fig-edge"))
    h, pts = math.tanh(1.0), []
    for _ in range(6):
        nxt = math.tanh(1.5 * h)
        pts += [(h, h), (h, nxt)]
        h = nxt
    pts.append((h, h))
    out.append(a.line(pts, "fig-edge"))
    hs = math.tanh(1.0)
    for _ in range(200):
        hs = math.tanh(1.5 * hs)
    slope = 1.5 * (1 - hs * hs)
    out.append(a.dot(hs, hs, "fig-d2", r=5))
    out.append(a.dot(0, 0, "fig-d1", r=5))
    out.append(a.dot(math.tanh(1.0), math.tanh(1.0), "fig-d3"))
    lx = 398
    out.append(f'<line x1="{lx}" y1="52" x2="{lx + 18}" y2="52" class="fig-s2"/>')
    out.append(text(lx + 24, 56, "w = 1.5", cls="fig-ink"))
    out.append(text(lx + 24, 72, "non-zero crossing at " + num(hs)))
    out.append(text(lx + 24, 88, "slope there " + num(slope, 2) + ": stable, holds"))
    out.append(text(lx + 24, 104, "staircase: 0.762 → " + num(math.tanh(1.5 * math.tanh(1.0))) + " → …"))
    out.append(f'<line x1="{lx}" y1="138" x2="{lx + 18}" y2="138" class="fig-s1"/>')
    out.append(text(lx + 24, 142, "w = 0.9", cls="fig-ink"))
    out.append(text(lx + 24, 158, "only crossing is 0"))
    out.append(text(lx + 24, 174, "staircase: 0.762 → 0.595 → …"))
    out.append(f'<line x1="{lx}" y1="208" x2="{lx + 18}" y2="208" class="fig-ref"/>')
    out.append(text(lx + 24, 212, "tomorrow = today"))
    out.append(text(lx + 24, 228, "(a settled value sits on it)"))
    out.append(f'<circle cx="{lx + 9}" cy="260" r="4" class="fig-d3"/>')
    out.append(text(lx + 24, 264, "shock day, h = 0.762"))
    return svg(W, H, "Quiet-day map of the one-unit cell: with weight 0.9 the curve meets the diagonal only at zero "
               "and the state steps down to it; with weight 1.5 it crosses again at 0.859 with slope 0.39 and the state "
               "steps up to that crossing", out)


def fig_lab_results():
    path = os.path.join(HERE, "out", "rnn_gradients.csv")
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    ks = [int(r["k"]) for r in rows]
    W, H = 680, 336
    out = []
    series = (("0.9", "fig-s1", "fig-d1"), ("1.0", "fig-s2", "fig-d2"), ("1.2", "fig-s3", "fig-d3"))
    panels = (("tanh", Ax(58, 62, 252, 276, (0, 60), (1e-11, 1e2), ylog=True), (-9, -6, -3, 0), "tanh RNN"),
              ("lin", Ax(392, 62, 572, 276, (0, 60), (1e-3, 1e6), ylog=True), (-3, 0, 3, 6), "linear RNN (no tanh)"))
    out.append(text(8, 18, "median over 8 seeds of ‖∂" + sub("h", "T") + "/∂" + sub("h", "T" + MINUS + "k")
                    + "‖₂, log scale; dots at lags 20, 40, 60; labels: value at lag 60", cls="fig-ink"))
    for key, a, exps, title in panels:
        out += a.frame([(1, "1"), (20, "20"), (40, "40"), (60, "60")], [(10.0 ** e, p10(e)) for e in exps],
                       xlabel="lag k (days)")
        out.append(text(a.x0, a.y0 - 12, title, cls="fig-ink"))
        out.append(f'<line x1="{f(a.x0)}" y1="{f(a.Y(1))}" x2="{f(a.x1)}" y2="{f(a.Y(1))}" class="fig-ref"/>')
        out.append(f'<line x1="{f(a.X(40))}" y1="{f(a.y0)}" x2="{f(a.X(40))}" y2="{f(a.y1)}" class="fig-ghost"/>')
        ends = []
        for rho, cls, dcls in series:
            vals = [float(r[f"{key}_rho{rho}"]) for r in rows]
            out.append(a.line(list(zip(ks, vals)), cls))
            for k in (20, 40, 60):
                out.append(a.dot(k, vals[ks.index(k)], dcls, r=3.5))
            ends.append((a.Y(vals[-1]), rho, vals[-1]))
        ends.sort()
        last = -100.0
        for y, rho, v in ends:
            y = max(y, last + 15)
            last = y
            lab = (f"{v:.2f}" if 0.01 <= v < 100 else sci(v))
            out.append(text(a.x1 + 8, y + 4, "ρ " + rho + ": " + lab, cls="fig-ink"))
    lx = 58
    for rho, cls, _ in series:
        out.append(f'<line x1="{lx}" y1="324" x2="{lx + 22}" y2="324" class="{cls}"/>')
        out.append(text(lx + 28, 328, "spectral radius ρ = " + rho))
        lx += 190
    return svg(W, H, "Measured medians of the state-sensitivity norm against lag for spectral radius 0.9, 1.0 and "
               "1.2, tanh and linear recurrent nets", out)


def lab_table():
    """The measured medians at the lags the questions use, as an HTML table (values straight from the CSV)."""
    with open(os.path.join(HERE, "out", "rnn_gradients.csv"), newline="") as fh:
        rows = {int(r["k"]): r for r in csv.DictReader(fh)}
    slopes = {}
    txt = os.path.join(HERE, "out", "rnn_gradients.txt")
    if os.path.exists(txt):
        with open(txt, encoding="utf-8") as fh:
            head = fh.read().split("LINEAR")[0]
        for m in re.finditer(r"rho=(\S+).*mean tanh slope (\S+), \|\|W\|\|_2 (\S+)", head):
            slopes[m.group(1)] = (m.group(2).rstrip(","), m.group(3))
    lags = (1, 5, 10, 20, 40, 60)

    def cell(v):
        v = float(v)
        return f"{v:.3g}" if 0.01 <= abs(v) < 1000 else sci(v, 2)

    out = ['<div class="tablewrap"><table class="cmp"><thead><tr><th>median ‖∂h<sub>T</sub>/∂h<sub>T−k</sub>‖₂</th>']
    out += [f"<th>k = {k}</th>" for k in lags]
    out.append("<th>tanh slope (mean over seeds, last 60 days, units)</th><th>‖W‖₂ (mean over seeds)</th></tr></thead><tbody>")
    for key, name in (("tanh", "tanh"), ("lin", "linear")):
        for rho in ("0.9", "1.0", "1.2"):
            out.append(f"<tr><th>{name}, ρ = {rho}</th>")
            out += [f"<td>{cell(rows[k][f'{key}_rho{rho}'])}</td>" for k in lags]
            s = slopes.get(rho, ("", ""))
            out.append(f"<td>{s[0] if key == 'tanh' else '1'}</td><td>{s[1]}</td></tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


# Shown only after X1: before it, this comparison hands over the construction X1 asks for (Astra, 2026-11-14).
EWMA_TABLE = (
    "<h3>A recurrence you already run by hand</h3>"
    "\\[ \\sigma^2_t = \\lambda\\, \\sigma^2_{t-1} + (1 - \\lambda)\\, r_t^2 \\]"
    '<div class="tablewrap"><table class="cmp"><thead><tr><th></th><th>EWMA variance</th><th>RNN state</th>'
    "<th>Gated memory</th></tr></thead><tbody>"
    "<tr><th>State</th><td>one number \\(\\sigma^2_t\\)</td><td>a vector \\(h_t\\)</td><td>one number \\(m_t\\)</td></tr>"
    "<tr><th>Update</th><td>fixed, linear</td><td>learned, nonlinear in the state</td>"
    "<td>learned, linear in the state</td></tr>"
    "<tr><th>Sensitivity to a small change \\(k\\) days earlier</th><td>\\(\\lambda^k\\)</td>"
    "<td>product of the trajectory's Jacobians</td><td>product of the keep-factors \\(f_t\\)</td></tr>"
    "<tr><th>Who sets the fading</th><td>you choose \\(\\lambda\\)</td><td>training, through \\(W\\) and the slopes</td>"
    "<td>training, day by day from the inputs</td></tr>"
    "</tbody></table></div>")


def figure(svg_html: str, caption: str, after: str = "") -> str:
    return ('<figure><div class="figscroll">' + svg_html + "</div><figcaption>" + caption + "</figcaption></figure>"
            + after)


def held_lab_results():
    return figure(fig_lab_results(),
                  "Measured, not illustrative: random untrained networks, 8 seeds, medians. The two panels have "
                  "different vertical ranges. The dashed vertical line marks lag 40; the table below has the values.", lab_table())


def held_c1_cobweb():
    return figure(fig_c1_cobweb(),
                  "Quiet-day map of E1's cell. A settled state sits where the curve meets the diagonal; the curve's "
                  "slope at that point is the per-day sensitivity ∂h<sub>t</sub>/∂h<sub>t−1</sub>. At 0.859 the state "
                  "still tells the shock history from the no-shock one, while a small change around it shrinks by "
                  "0.39 per day: holding a fact and passing on sensitivity are different things.")


def held_x1_memory():
    return figure(fig_x1_model(revealed=True),
                  "One way to fill in the question marks, with each day's decision read from that day's inputs only: "
                  "a keep-factor per day. Along the memory path a small change is multiplied by the product of the "
                  "keep-factors over forty days, not by 0.72<sup>40</sup>.", EWMA_TABLE)


FIGS = {
    "e1-histories": fig_e1_histories, "e1-trace": fig_e1_trace, "e1-unrolled": fig_e1_unrolled,
    "e2-chain": fig_e2_chain, "e2-decay": fig_e2_decay, "e2-slope": fig_e2_slope, "e2b-ellipse": fig_e2b_ellipse,
    "r1-bend": fig_r1_bend, "r2-graph": fig_r2_graph, "r2-slope": fig_r2_slope, "x1-model": fig_x1_model,
}
HELD = {"lab-results": held_lab_results, "c1-cobweb": held_c1_cobweb, "x1-memory": held_x1_memory}


def inject(page: str) -> int:
    with open(page, encoding="utf-8") as fh:
        t = fh.read()
    missing, used = [], 0
    for name, fn in FIGS.items():
        pat = re.compile(r"(<!--FIG:" + re.escape(name) + r"-->).*?(<!--/FIG:" + re.escape(name) + r"-->)", re.S)
        if not pat.search(t):
            missing.append(name)
            continue
        body = fn()
        t = pat.sub(lambda m, b=body: m.group(1) + b + m.group(2), t)
        used += 1
    for name in re.findall(r"<!--FIG:([\w-]+)-->", t):
        if name not in FIGS and name not in HELD:
            print(f"FAIL: page marker FIG:{name} has no figure function")
            return 1
    with open(page, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(t)
    print(f"injected {used} figure(s) into {page}" + (f"; no marker for: {', '.join(missing)}" if missing else ""))
    return 0


def reveal(page: str, name: str) -> int:
    """Put a held figure on the page at its <!--HELD:name--> marker (after the owner's answer is in)."""
    if name not in HELD:
        print(f"FAIL: no held figure {name}; have: {', '.join(HELD)}")
        return 1
    with open(page, encoding="utf-8") as fh:
        t = fh.read()
    mark = f"<!--HELD:{name}-->"
    shown = re.compile(r"<!--SHOWN:" + re.escape(name) + r"-->.*?<!--/SHOWN:" + re.escape(name) + r"-->", re.S)
    body = f"<!--SHOWN:{name}-->" + HELD[name]() + f"<!--/SHOWN:{name}-->"
    if mark in t:
        t = t.replace(mark, body)
    elif shown.search(t):
        t = shown.sub(lambda m: body, t)
    else:
        print(f"FAIL: {page} has no {mark} marker")
        return 1
    with open(page, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(t)
    print(f"revealed {name} on {page}; republish the page")
    return 0


def main(argv):
    if len(argv) == 2 and argv[0] == "--inject":
        return inject(argv[1])
    if len(argv) == 2 and argv[0] == "--held":
        os.makedirs(argv[1], exist_ok=True)
        for name, fn in HELD.items():
            p = os.path.join(argv[1], name + ".html")
            with open(p, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(fn() + "\n")
            print("wrote", p)
        return 0
    if len(argv) == 3 and argv[0] == "--reveal":
        return reveal(argv[1], argv[2])
    if argv == ["--numbers"]:
        for k, v in numbers().items():
            print(f"{k:14s} {v:.6g}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
