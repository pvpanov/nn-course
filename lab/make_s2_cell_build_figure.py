"""Staged construction of the LSTM cell (S2 page, part 3): four aligned rows, one change per row.

    python -I lab/make_s2_cell_build_figure.py page/stateful-nets-s2.html   # inject between the FIG markers
    python -I lab/make_s2_cell_build_figure.py                              # print the SVG

Layout after Astra's suggestion (tutor-reviews/2026-12-09-astra-lstm-construction.md, section 4): the same
positions in every row, the new connection of each row in the accent colour. No computed numbers.
"""
import re
import sys
from pathlib import Path

NAME = "cell-build"
W, H = 680, 476
X0, XK, XP, XE = 110, 220, 380, 600
ROWS = [52, 162, 272, 382]
ACC = ' style="fill: var(--accent)"'


def sub(base: str, s: str) -> str:
    return f'{base}<tspan dy="4" font-size="9">{s}</tspan><tspan dy="-4" font-size="9"> </tspan>'


def text(x, y, body, cls="fig-lbl", anchor="middle", extra="") -> str:
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" class="{cls}"{extra}>{body}</text>'


def node(x, y, sym, r=12) -> str:
    return f'<circle cx="{x}" cy="{y}" r="{r}" class="fig-node"/>' + text(x, y + 4, sym)


def row(i: int, y: int) -> list[str]:
    title = ["1 · fixed keep", "2 · learned keep", "3 · independent write", "4 · separate read"][i]
    state = "s" if i == 3 else "h"
    keep = "α" if i == 0 else sub("f", "t")
    out = [text(10, y - 30, title, "fig-val", "start")]
    # state line and the content feed (drawn first, nodes go on top)
    out.append(f'<line x1="{X0}" y1="{y}" x2="{XE - 9}" y2="{y}" class="flow" marker-end="url(#cb-arr)"/>')
    out.append(f'<line x1="{XP}" y1="{y + 57}" x2="{XP}" y2="{y + 12}" class="flow"/>')
    if i == 1:  # one gate sets both fractions
        out.append(f'<path d="M {XK} {y + 12} L {XK} {y + 36} L 312 {y + 36}" class="s-hl" stroke-dasharray="4 3"/>')
        out.append(text(XK + 8, y + 62, "one gate, both fractions", "fig-tick", "start"))
    if i == 2:  # the write fraction gets its own gate
        out.append(f'<line x1="336" y1="{y + 36}" x2="{XP - 11}" y2="{y + 36}" class="s-hl"/>')
        out.append(text(XP + 22, y + 40, "example: f = 0.02, g = 0.10", "fig-tick", "start"))
    if i == 3:  # read branch: tanh, then the output gate
        out.append(f'<path d="M 470 {y} L 470 {y + 36} L 529 {y + 36}" class="s-hl"/>')
        out.append(f'<line x1="551" y1="{y + 36}" x2="{XE - 9}" y2="{y + 36}" class="s-hl" marker-end="url(#cb-arr-hl)"/>')
        out.append(f'<line x1="540" y1="{y + 59}" x2="540" y2="{y + 47}" class="s-hl"/>')
        out.append(f'<rect x="448" y="{y + 26}" width="44" height="20" rx="4" class="fig-node"/>')
        out.append(text(470, y + 40, "tanh"))
        out.append(node(540, y + 36, "×", 11))
        out.append(text(540, y + 73, sub("q", "t"), "fig-val", "middle", ACC))
        out.append(text(XE + 4, y + 40, sub("h", "t"), "fig-val", "start", ACC))
    out.append(node(XK, y, "×"))
    out.append(node(XP, y, "+"))
    out.append(node(XP, y + 36, "×", 11))
    out.append(text(XK, y - 20, keep, "fig-val", "middle", ACC if i == 1 else ""))
    write = ["1 − α", "1 − " + sub("f", "t"), sub("g", "t"), sub("g", "t")][i]
    out.append(text(XP - 18 if i != 2 else 330, y + 40, write, "fig-val", "end", ACC if i == 2 else ""))
    out.append(text(XP, y + 71, sub("c", "t"), "fig-val"))
    out.append(text(X0 - 8, y + 4, sub(state, "t−1"), "fig-val", "end"))
    out.append(text(XE + 4, y + 4, sub(state, "t"), "fig-val", "start"))
    return out


def svg() -> str:
    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Four stages of building the LSTM cell: a fixed keep '
             'fraction alpha; a learned keep fraction f t that also sets the write fraction; an independent write '
             'gate g t; a separate cell state s t read through tanh and the output gate q t">',
             '<defs>'
             '<marker id="cb-arr" viewBox="0 0 10 10" refX="0" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" '
             'markerHeight="9" orient="auto"><path d="M0,0 L10,5 L0,10 z" class="fig-head"/></marker>'
             '<marker id="cb-arr-hl" viewBox="0 0 10 10" refX="0" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" '
             'markerHeight="9" orient="auto"><path d="M0,0 L10,5 L0,10 z" class="fig-head-hl"/></marker>'
             '</defs>']
    for i, y in enumerate(ROWS):
        parts += row(i, y)
    parts.append("</svg>")
    return "".join(parts)


def inject(page: Path) -> None:
    text_ = page.read_text(encoding="utf-8")
    block = f"<!--FIG:{NAME}-->{svg()}<!--/FIG:{NAME}-->"
    pat = re.compile(rf"<!--FIG:{NAME}-->.*?<!--/FIG:{NAME}-->", re.S)
    if not pat.search(text_):
        sys.exit(f"FAIL: markers <!--FIG:{NAME}--> ... <!--/FIG:{NAME}--> not found in {page}")
    page.write_text(pat.sub(lambda _m: block, text_), encoding="utf-8")
    print(f"injected {NAME} into {page}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        inject(Path(sys.argv[1]))
    else:
        print(svg())
