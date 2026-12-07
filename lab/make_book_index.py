"""Build a local section index for the downloaded Deep Learning book (Goodfellow, Bengio, Courville).

Reads the chapter HTML files (pdf2htmlEX output from deeplearningbook.org) in the book folder, finds every
numbered heading (8, 8.2, 8.2.5) with the page it sits on, and writes index.html there: one link per heading
to <chapter>.html#pf<page>, with a filter box.

Usage: python -I make_book_index.py <book folder>
"""
import html
import re
import sys
from pathlib import Path

CHAPTERS = [
    (1, "intro", "Introduction"),
    (2, "linear_algebra", "Linear Algebra"),
    (3, "prob", "Probability and Information Theory"),
    (4, "numerical", "Numerical Computation"),
    (5, "ml", "Machine Learning Basics"),
    (6, "mlp", "Deep Feedforward Networks"),
    (7, "regularization", "Regularization for Deep Learning"),
    (8, "optimization", "Optimization for Training Deep Models"),
    (9, "convnets", "Convolutional Networks"),
    (10, "rnn", "Sequence Modeling: Recurrent and Recursive Nets"),
    (11, "guidelines", "Practical Methodology"),
    (12, "applications", "Applications"),
    (13, "linear_factors", "Linear Factor Models"),
    (14, "autoencoders", "Autoencoders"),
    (15, "representation", "Representation Learning"),
    (16, "graphical_models", "Structured Probabilistic Models for Deep Learning"),
    (17, "monte_carlo", "Monte Carlo Methods"),
    (18, "partition", "Confronting the Partition Function"),
    (19, "inference", "Approximate Inference"),
    (20, "generative_models", "Deep Generative Models"),
]
OTHER = [
    ("TOC", "Table of contents (as printed)"),
    ("acknowledgements", "Acknowledgements"),
    ("notation", "Notation"),
    ("part_basics", "Part I: Applied Math and Machine Learning Basics"),
    ("part_practical", "Part II: Deep Networks: Modern Practices"),
    ("part_research", "Part III: Deep Learning Research"),
    ("bib", "Bibliography"),
    ("index-", "Index"),
]

PAGE_RE = re.compile(r'<div id="pf([0-9a-f]+)" class="pf')
LINE_RE = re.compile(r'<div class="t [^"]*">(.*?)</div>', re.S)
TAG_RE = re.compile(r"<[^>]+>")
HEAD_RE = re.compile(r"^(\d+(?:\.\d+){1,2})\s+(\S.*)$")


def pages(text):
    """Yield (hex page id, [text lines]) for every page of a pdf2htmlEX file."""
    marks = [(m.start(), m.group(1)) for m in PAGE_RE.finditer(text)]
    for i, (pos, pid) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(text)
        lines = []
        for m in LINE_RE.finditer(text, pos, end):
            raw = TAG_RE.sub("", m.group(1))
            line = re.sub(r"\s+", " ", html.unescape(raw)).strip()
            if line:
                lines.append(line)
        yield pid, lines


def successors(num):
    """Heading numbers that may follow `num` (a tuple) in document order."""
    out = []
    if len(num) == 1:
        out.append(num + (1,))
    if len(num) == 2:
        out.append(num + (1,))
        out.append((num[0], num[1] + 1))
    if len(num) == 3:
        out.append((num[0], num[1], num[2] + 1))
        out.append((num[0], num[1] + 1))
    return out


def page_number(lines):
    for line in reversed(lines[-3:]):
        if re.fullmatch(r"\d{1,3}", line):
            return int(line)
    return None


def scan(folder, chapter, stem):
    text = (folder / f"{stem}.html").read_text(encoding="utf-8", errors="replace")
    found = []
    current = (chapter,)
    first_page = None
    for idx, (pid, lines) in enumerate(pages(text)):
        book_page = page_number(lines)
        if first_page is None and book_page is not None:
            first_page = book_page - idx
        if first_page is not None:
            book_page = first_page + idx
        for line in lines:
            m = HEAD_RE.match(line)
            if not m:
                continue
            num = tuple(int(p) for p in m.group(1).split("."))
            title = m.group(2).strip()
            if num in successors(current) and title[0].isupper() and len(title) < 90:
                found.append((num, title, pid, idx))
                current = num
    return first_page, found


def main():
    folder = Path(sys.argv[1])
    rows = []
    report = []
    for chapter, stem, title in CHAPTERS:
        first_page, found = scan(folder, chapter, stem)
        rows.append(("ch", str(chapter), title, f"{stem}.html", first_page))
        for num, head, pid, idx in found:
            kind = "sec" if len(num) == 2 else "sub"
            page = first_page + idx if first_page is not None else None
            rows.append((kind, ".".join(map(str, num)), head, f"{stem}.html#pf{pid}", page))
        report.append(f"{chapter:>2} {stem:<18} first page {first_page}  headings {len(found)}")

    items = []
    for kind, num, title, href, page in rows:
        p = f'<span class="p">p. {page}</span>' if page is not None else ""
        items.append(
            f'<li class="{kind}" data-k="{html.escape((num + " " + title).lower())}">'
            f'<a href="{href}"><span class="n">{num}</span> {html.escape(title)}</a>{p}</li>'
        )
    other = "".join(f'<li class="sec"><a href="{s}.html">{html.escape(t)}</a></li>' for s, t in OTHER)
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Deep Learning (Goodfellow, Bengio, Courville): local index</title>
<style>
:root {{ --bg:#fbfaf7; --fg:#1d1c1a; --mut:#6b6860; --acc:#1f5fa8; --line:#e2dfd8; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#17181a; --fg:#e7e5e0; --mut:#9a978f; --acc:#8ab8ee; --line:#2c2e31; }} }}
body {{ background:var(--bg); color:var(--fg); font:15px/1.45 system-ui, sans-serif; margin:0; padding:16px; }}
main {{ max-width:820px; margin:0 auto; }}
h1 {{ font-size:19px; margin:4px 0 2px; }}
.sub0 {{ color:var(--mut); margin:0 0 12px; font-size:13px; }}
input {{ width:100%; box-sizing:border-box; font:inherit; padding:9px 11px; border:1px solid var(--line);
  border-radius:6px; background:transparent; color:var(--fg); position:sticky; top:8px; }}
ul {{ list-style:none; padding:0; margin:12px 0; }}
li {{ display:flex; justify-content:space-between; gap:12px; padding:2px 0; }}
li.ch {{ margin-top:14px; padding-top:8px; border-top:1px solid var(--line); font-weight:650; }}
li.sec {{ padding-left:14px; }}
li.sub {{ padding-left:34px; font-size:14px; }}
a {{ color:var(--acc); text-decoration:none; }} a:hover {{ text-decoration:underline; }}
.n {{ color:var(--fg); font-variant-numeric:tabular-nums; margin-right:4px; }}
.p {{ color:var(--mut); font-size:13px; white-space:nowrap; font-variant-numeric:tabular-nums; }}
</style></head><body><main>
<h1>Deep Learning: local index</h1>
<p class="sub0">Goodfellow, Bengio, Courville (2016), chapters as published at deeplearningbook.org. Each link opens
the chapter at the page where the heading starts.</p>
<input id="q" placeholder="Filter: a section number (8.2.5) or words (long-term)" autofocus>
<ul id="list">
{chr(10).join(items)}
</ul>
<ul>{other}</ul>
</main><script>
const q = document.getElementById('q');
const lis = [...document.querySelectorAll('#list li')];
q.addEventListener('input', () => {{
  const s = q.value.trim().toLowerCase();
  for (const li of lis) {{
    const k = li.dataset.k;
    li.style.display = !s || k.startsWith(s) || k.includes(' ' + s) || (s.length > 2 && k.includes(s)) ? '' : 'none';
  }}
}});
</script></body></html>
"""
    (folder / "index.html").write_text(page, encoding="utf-8")
    print("\n".join(report))
    print(f"rows {len(rows)} -> {folder / 'index.html'}")


if __name__ == "__main__":
    main()
