#!/usr/bin/env python3
"""Download open-access arXiv papers for the unified NN architectures & optimization course.

Polite sequential downloader (1.5s spacing, custom User-Agent, verifies %PDF- header) into
./sources/.
"""
from __future__ import annotations

import pathlib
import sys
import time
import urllib.request

SOURCES_DIR = pathlib.Path(__file__).resolve().parent.parent / "sources"

ARXIV_PAPERS = [
    # Optimization, Weight Updates, SAM, Tail Averaging
    ("loshchilov2019-adamw", "1711.05101", "Decoupled Weight Decay Regularization (AdamW)"),
    ("izmailov2018-swa", "1803.05407", "Averaging Weights Leads to Wider Optima and Better Generalization (SWA)"),
    ("foret2021-sam", "2010.01412", "Sharpness-Aware Minimization for Efficiently Improving Generalization (SAM)"),
    ("defazio2024-schedule-free", "2405.15682", "The Road Less Scheduled (Schedule-Free AdamW / Tail Averaging)"),
    ("chen2023-lion", "2302.06675", "Symbolic Discovery of Optimization Algorithms (Lion)"),
    # Tabular DL: ResNet-MLP, FT-Transformer, Numerical Embeddings, TabM
    ("gorishniy2021-rtdl-ft-transformer", "2106.11959", "Revisiting Deep Learning Models for Tabular Data (ResNet-MLP, FT-Transformer)"),
    ("gorishniy2022-num-embeddings", "2203.05556", "On Embeddings for Numerical Features in Tabular Deep Learning"),
    ("gorishniy2024-tabm", "2410.24210", "TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling"),
    # Convolutions & TCN
    ("bai2018-tcn", "1803.01271", "An Empirical Evaluation of Generic Convolutional and Recurrent Networks (TCN)"),
    # Modern Recurrence & SSMs: S4, Griffin (RG-LRU), Mamba-1, Mamba-2
    ("gu2021-s4", "2111.00396", "Efficiently Modeling Long Sequences with Structured State Spaces (S4)"),
    ("orvieto2023-lru", "2303.06349", "Resurrecting Recurrent Neural Networks for Long Sequences (LRU)"),
    ("de2024-griffin-rglru", "2402.19427", "Griffin: Mixing Gated Linear Recurrences with Local Attention (RG-LRU)"),
    ("gu2023-mamba", "2312.00752", "Mamba: Linear-Time Sequence Modeling with Selective State Spaces"),
    ("dao2024-mamba2", "2405.21060", "Transformers are SSMs: Generalized Models and Efficient Algorithms (Mamba-2)"),
    # Attention, Axial, MAE, Gated DeltaNet, Kimi Linear (KDA)
    ("vaswani2017-attention", "1706.03762", "Attention Is All You Need"),
    ("su2021-rope", "2104.09864", "RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE)"),
    ("ho2019-axial-attention", "1912.12180", "Axial Attention in Multidimensional Transformers"),
    ("he2022-mae", "2111.06377", "Masked Autoencoders Are Scalable Vision Learners (MAE)"),
    ("nie2023-patchtst", "2211.14730", "A Time Series is Worth 64 Words: Long-Term Forecasting with Transformers (PatchTST)"),
    ("yang2024-gated-deltanet", "2412.06464", "Gated Delta Networks: Improving Mamba2 with Delta Rule"),
    ("kimi2025-kda-kimi-linear", "2510.26692", "Kimi Linear: An Expressive, Efficient Attention Architecture (KDA)"),
]

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) LearnSkillResearch/1.0"}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    SOURCES_DIR.mkdir(parents=True, exist_ok=True)
    ok = 0
    failed = []
    for slug, arxiv_id, title in ARXIV_PAPERS:
        folder = SOURCES_DIR / slug
        folder.mkdir(parents=True, exist_ok=True)
        pdf_path = folder / f"{arxiv_id}.pdf"
        if pdf_path.exists() and pdf_path.stat().st_size > 10_000 and pdf_path.read_bytes()[:5] == b"%PDF-":
            print(f"HAVE  {slug} ({arxiv_id}.pdf, {pdf_path.stat().st_size // 1024} KiB)")
            ok += 1
            continue
        url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = resp.read()
            if not data.startswith(b"%PDF-"):
                failed.append((slug, arxiv_id, f"not a PDF ({data[:40]!r})"))
                print(f"FAIL  {slug} ({arxiv_id}): response was not a PDF")
                continue
            pdf_path.write_bytes(data)
            (folder / "README.txt").write_text(f"{title}\nhttps://arxiv.org/abs/{arxiv_id}\n", encoding="utf-8")
            print(f"OK    {slug} ({arxiv_id}.pdf, {len(data) // 1024} KiB)")
            ok += 1
            time.sleep(1.2)
        except Exception as e:
            failed.append((slug, arxiv_id, str(e)))
            print(f"FAIL  {slug} ({arxiv_id}): {e}")
    print(f"\nSummary: {ok}/{len(ARXIV_PAPERS)} ready, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
