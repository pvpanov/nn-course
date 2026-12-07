"""Figures for the stateful-nets session 2 page, drawn from the lab's measured CSVs (stdlib only).

    python make_s2_figures.py ../page/stateful-nets-s2.html     # fills <!--FIG:name-->...<!--/FIG:name-->

Series: plain tanh net and leaky tanh net (alpha 0.9), spectral radius 0.9, input scale 0.5, median of 8 seeds
(out/rnn_gradients.csv, out/rnn_gradients_leak0.9.csv), plus the reference 0.9^k.
"""
import csv
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
X0, X1, Y0, Y1 = 58, 442, 18, 250          # plot area
KMAX, TOP, BOT = 60, 1, -10                 # lags 0..60, log10 from 10^1 down to 10^-10
SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def col(path, name):
    with open(os.path.join(HERE, "out", path), newline="") as fh:
        return {int(r["k"]): float(r[name]) for r in csv.DictReader(fh)}


def px(k):
    return X0 + (X1 - X0) * k / KMAX


def py(v):
    return Y0 + (Y1 - Y0) * (TOP - math.log10(v)) / (TOP - BOT)


def path(series):
    return " ".join(f"{'M' if i == 0 else 'L'}{px(k):.1f},{py(v):.1f}" for i, (k, v) in enumerate(sorted(series.items())))


def short(v):
    if v >= 0.01:
        return f"{v:.2g}"
    e = math.floor(math.log10(v))
    return f"{v / 10 ** e:.1f}×10{str(e).translate(SUP)}"


def decay(series, label):
    """series: list of (name, {k: value}, css class)."""
    out = [f'<svg viewBox="0 0 520 292" role="img" aria-label="{label}">']
    for e in range(0, BOT - 1, -2):
        y = py(10.0 ** e)
        out.append(f'<line x1="{X0}" y1="{y:.1f}" x2="{X1}" y2="{y:.1f}" class="fig-grid"/>')
        lab = "1" if e == 0 else "10" + str(e).translate(SUP)
        out.append(f'<text x="{X0 - 8}" y="{y + 4:.1f}" text-anchor="end" class="fig-tick">{lab}</text>')
    for k in range(0, KMAX + 1, 10):
        out.append(f'<text x="{px(k):.1f}" y="{Y1 + 16}" text-anchor="middle" class="fig-tick">{k}</text>')
    out.append(f'<line x1="{X0}" y1="{Y1}" x2="{X1}" y2="{Y1}" class="fig-axis"/>')
    out.append(f'<line x1="{X0}" y1="{Y0}" x2="{X0}" y2="{Y1}" class="fig-axis"/>')
    out.append(f'<line x1="{px(40):.1f}" y1="{Y0}" x2="{px(40):.1f}" y2="{Y1}" class="fig-mark"/>')
    out.append(f'<text x="{(X0 + X1) / 2:.1f}" y="{Y1 + 34}" text-anchor="middle" class="fig-tick">lag k (steps back)</text>')
    for i, (name, data, cls) in enumerate(series):
        out.append(f'<path d="{path(data)}" class="{cls}"/>')
        v = data[40]
        out.append(f'<circle cx="{px(40):.1f}" cy="{py(v):.1f}" r="3.5" class="{cls}-dot"/>')
        out.append(f'<text x="{px(40) + 7:.1f}" y="{py(v) - 6:.1f}" class="fig-val">{short(v)}</text>')
        ly = 196 + 18 * i
        out.append(f'<line x1="{X0 + 14}" y1="{ly}" x2="{X0 + 42}" y2="{ly}" class="{cls}"/>')
        out.append(f'<text x="{X0 + 48}" y="{ly + 4}" class="fig-tick">{name}</text>')
    out.append("</svg>")
    return "".join(out)


def sig(z):
    return 1.0 / (1.0 + math.exp(-z))


def linplot(label, xlo, xhi, xticks, xlabel, series, marks, notes, legend_at, ylabels=(0, 0.25, 0.5, 0.75, 1)):
    """Linear axes, y from 0 to 1. series: (name, [(x, y)...], css class). marks: x of dashed verticals.
    notes: (x, y, text, dx, dy, css class of the dot)."""
    def qx(x):
        return X0 + (X1 - X0) * (x - xlo) / (xhi - xlo)

    def qy(y):
        return Y1 - (Y1 - Y0) * y

    out = [f'<svg viewBox="0 0 520 292" role="img" aria-label="{label}">']
    for y in ylabels:
        out.append(f'<line x1="{X0}" y1="{qy(y):.1f}" x2="{X1}" y2="{qy(y):.1f}" class="fig-grid"/>')
        out.append(f'<text x="{X0 - 8}" y="{qy(y) + 4:.1f}" text-anchor="end" class="fig-tick">{y:g}</text>')
    for x in xticks:
        out.append(f'<text x="{qx(x):.1f}" y="{Y1 + 16}" text-anchor="middle" class="fig-tick">{x:g}</text>')
    out.append(f'<line x1="{X0}" y1="{Y1}" x2="{X1}" y2="{Y1}" class="fig-axis"/>')
    out.append(f'<line x1="{X0}" y1="{Y0}" x2="{X0}" y2="{Y1}" class="fig-axis"/>')
    for x in marks:
        out.append(f'<line x1="{qx(x):.1f}" y1="{Y0}" x2="{qx(x):.1f}" y2="{Y1}" class="fig-mark"/>')
    out.append(f'<text x="{(X0 + X1) / 2:.1f}" y="{Y1 + 34}" text-anchor="middle" class="fig-tick">{xlabel}</text>')
    lx, ly = legend_at
    for i, (name, pts, cls) in enumerate(series):
        d = " ".join(f"{'M' if j == 0 else 'L'}{qx(x):.1f},{qy(y):.1f}" for j, (x, y) in enumerate(pts))
        out.append(f'<path d="{d}" class="{cls}"/>')
        out.append(f'<line x1="{lx}" y1="{ly + 18 * i}" x2="{lx + 28}" y2="{ly + 18 * i}" class="{cls}"/>')
        out.append(f'<text x="{lx + 34}" y="{ly + 18 * i + 4}" class="fig-tick">{name}</text>')
    for x, y, text, dx, dy, cls in notes:
        out.append(f'<circle cx="{qx(x):.1f}" cy="{qy(y):.1f}" r="3.5" class="{cls}-dot"/>')
        out.append(f'<text x="{qx(x) + dx:.1f}" y="{qy(y) + dy:.1f}" class="fig-val">{text}</text>')
    out.append("</svg>")
    return "".join(out)


def gate_curve():
    """Part 3: the gate value sigma(z) and its 40th power against the gate input z."""
    zs = [-2 + 0.1 * i for i in range(101)]
    z_half = math.log(0.5 ** (1 / 40) / (1 - 0.5 ** (1 / 40)))            # 4.047
    notes = [(1, sig(1), f"{sig(1):.3f}", 8, 14, "s-main"), (1, sig(1) ** 40, "3.6×10⁻⁶", 8, -8, "s-hl"),
             (z_half, sig(z_half), f"{sig(z_half):.3f}", 8, 17, "s-main"), (z_half, sig(z_half) ** 40, "0.50", 10, 14, "s-hl")]
    print(f"gate-curve: z_half {z_half:.3f}; sigma(1) {sig(1):.4f}, ^40 {sig(1) ** 40:.3g}; sigma(z_half) {sig(z_half):.4f}")
    return linplot("Gate value sigma of z and its 40th power against the gate input z", -2, 8, range(-2, 9, 2), "gate input z",
                   [("gate value σ(z)", [(z, sig(z)) for z in zs], "s-main"),
                    ("σ(z)⁴⁰: kept over 40 steps", [(z, sig(z) ** 40) for z in zs], "s-hl")],
                   [1, z_half], notes, (300, 210))


def event_trace():
    """Part 4: feature level steps 0.2 -> 0.9 on day 6 (the event day); fixed decay 0.94 against the gated unit."""
    b = math.log(0.94 / 0.06)
    fixed, gated = 0.2, 0.2
    ys, fs, gs = [], [], []
    for day in range(1, 31):
        y = 0.9 if day >= 6 else 0.2
        u = sig(b - 10.0 * (1 if day == 6 else 0))
        gated = u * gated + (1 - u) * y
        fixed = 0.94 * fixed + 0.06 * y
        ys.append((day, y)); fs.append((day, fixed)); gs.append((day, gated))
    step = [(1, 0.2), (5, 0.2), (6, 0.9), (30, 0.9)]
    notes = [(16, fs[15][1], f"{fs[15][1]:.2f}", 8, 16, "s-main"), (6, gs[5][1], f"{gs[5][1]:.2f}", -34, -6, "s-hl")]
    print(f"event-trace: day 6 fixed {fs[5][1]:.3f} gated {gs[5][1]:.4f}; day 16 fixed {fs[15][1]:.3f} gated {gs[15][1]:.4f}; "
          f"u ordinary {sig(b):.3f}, u event {sig(b - 10):.2e}")
    return linplot("Feature level stepping from 0.2 to 0.9 on day 6, tracked by a fixed 0.94 average and by the gated unit",
                   1, 30, [1, 6, 11, 16, 21, 26], "day",
                   [("feature y", step, "s-ref"), ("fixed keep fraction 0.94", fs, "s-main"),
                    ("gated unit, u = σ(2.75 − 10 e)", gs, "s-hl")],
                   [6], notes, (236, 202))


def main(page):
    plain = col("rnn_gradients.csv", "tanh_rho0.9")
    leaky = col("rnn_gradients_leak0.9.csv", "tanh_rho0.9")
    ref = {k: 0.9 ** k for k in range(1, KMAX + 1)}
    figs = {
        "gate-curve": gate_curve(),
        "event-trace": event_trace(),
        "decay-plain": decay(
            [("measured, plain tanh net", plain, "s-main"), ("0.9^k: the eigenvalue picture", ref, "s-ref")],
            "Norm of the k-step Jacobian product against lag, log scale: measured plain tanh net and the curve 0.9 to the power k"),
        "decay-leaky": decay(
            [("measured, leaky net (alpha 0.9)", leaky, "s-hl"), ("measured, plain tanh net", plain, "s-main"),
             ("0.9^k: the self-loop alone", ref, "s-ref")],
            "Norm of the k-step Jacobian product against lag, log scale: leaky net, plain net and the curve 0.9 to the power k"),
    }
    with open(page, encoding="utf-8") as fh:
        html = fh.read()
    for name, svg in figs.items():
        pat = re.compile(rf"(<!--FIG:{name}-->).*?(<!--/FIG:{name}-->)", re.S)
        html, n = pat.subn(lambda m: m.group(1) + svg + m.group(2), html)
        print(f"{name}: {n} marker(s) filled")
    with open(page, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(html)
    print(f"plain k=1 {plain[1]:.3g} k=40 {plain[40]:.3g}; leaky k=40 {leaky[40]:.3g}; 0.9^40 {ref[40]:.3g}")


if __name__ == "__main__":
    main(sys.argv[1])
