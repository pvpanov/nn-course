# Neural Network Architectures, Optimization & Backtest Integrity

Self-study course on neural network architectures, low-SNR optimization, batching, and backtest-to-live inference parity for noisy, non-stationary financial panel and time-series modeling (26 modules across 6 stages, ~45 minutes per module).

Built and stress-tested across three frontier models (**Gemini 4 Carbon**, **Claude Fable 5.2**, and **GPT-6.2 Astra**), combining primary-source derivations, low-SNR failure analyses, interactive HTML study pages with inline MathJax + SVG figures, and compact PyTorch/NumPy pitfall labs.

## Course Spine (6 Stages, 26 Modules)

Full module ledger: [`syllabus/coverage.md`](syllabus/coverage.md) · 3-model design synthesis: [`syllabus/reviews/2026-12-06-synthesis.md`](syllabus/reviews/2026-12-06-synthesis.md) · Commute talks & reads: [`syllabus/train-queue.md`](syllabus/train-queue.md)

1. **Stage 1 — Recurrence, Gates & Stateful Session Memory (`m01`–`m05`)**
   - `m01`: Affine collapse, 1-unit tanh latch fixed point, BPTT Jacobian product (`pages/session-01-rnn-latch-and-bptt.html`)
   - `m02`: Spectral radius vs operator 2-norm, Pascanu bound gap, leaky units (`pages/session-02-jacobians-leaks-and-gates.html`, Parts 1–2)
   - `m03`: Input-dependent forget gates, 1-gate GRU convex-hull bound vs 2-gate LSTM additive cell (`pages/session-02-jacobians-leaks-and-gates.html`, Parts 3–4)
   - `m04`: State-free gates, LRU to **RG-LRU** (Griffin), root gate, $\sqrt{1-a^2}$ AR(1) variance trap, associative scan
   - `m05`: **GRU with session memory** — intraday + overnight carry, reset vs `.detach()` TBTT, instrument-keyed vs slot-keyed state
2. **Stage 2 — Cross-Sectional Foundations, Batching & Backtest Parity (`m06`–`m08`)**
   - `m06`: **MLP on rank-to-normal** copula transform + plain snapshot MLP; dispersion & universe-shift destruction
   - `m07`: Row vs date-grouped vs multi-date batching, intra-date design effect $1+(N-1)\rho$, daily IC/ranking losses & **Scorer nets**
   - `m08`: **Batch invariance in NN backtests** — GPU split-K / reduction-order trade flips & amplifiers (Optiver, Thinking Machines) + BatchNorm/padding parity harness
3. **Stage 3 — Optimization, Weight Updates & Generalization under Low SNR (`m09`–`m11`)**
   - `m09`: SGD/momentum to **Adam & AdamW** under noise — stationary noise ball, $\sqrt{B}$ scaling, decoupled weight-decay equilibrium, $\beta_2$ crash-day blackout
   - `m10`: **Tail averaging** — Polyak-Ruppert, EMA autocorrelation vs drift lag, SWA, LAWA, **Schedule-Free AdamW**
   - `m11`: **SAM / ASAM** noisy minibatch Jacobian penalty & date-local perturbations + **Muon / Lion** polar-factor & sign updates + Huber loss
4. **Stage 4 — Tabular Deep Learning & Modular Composition (`m12`–`m17`)**
   - `m12`: **Residual MLP** + piecewise-linear & periodic numerical embeddings; LayerNorm vs BatchNorm
   - `m13`: **TabM** rank-1 BatchEnsemble weight sharing; cross-member prediction averaging vs iterate weight averaging
   - `m14`: **Conditional Factor MLP** $\beta_\theta(x_{i,t})^\top \mathbb{E}_t[f_{t+h}]$, rotational indeterminacy, contemporaneous factor look-ahead trap
   - `m15`: **Multi-horizon MLP** heads, overlapping increment covariance $\min(h,k)$, GLS increment decomposition & purge gaps
   - `m16`: **Gate nets** — GLU feature gating, MoE router collapse/starvation at low SNR, trade-or-pass abstention gates
   - `m17`: **Add-on nets** on frozen baselines — $X^\top r = \lambda \hat{w}_\lambda$ shrinkage-reversal toward OLS, out-of-time cross-fitting
5. **Stage 5 — Convolutions & Selective State Spaces (`m18`–`m20`)**
   - `m18`: **Convolutional Nets** — locality, translation equivariance, $1\times 1$ channel mixing, 2D `(strike, expiry)` & order-book boundary pitfalls
   - `m19`: **Temporal Convolution & TCN** — causal padding, dilated receptive fields, residual TCN vs gated WaveNet (FIR)
   - `m20`: LTI ZOH bridge (FIR vs IIR) to **Mamba-1** — selective $(\Delta_t, B_t, C_t)$, irregular market-clock gaps, real-decay oscillation bound
6. **Stage 6 — Attention, Panel Transformers, KDA & Self-Supervision (`m21`–`m26`)**
   - `m21`: **Attention & pre-norm Transformers** — convex-hull bound, causal masks, RoPE/ALiBi on irregular timestamps, low-SNR score dilution
   - `m22`: **FT-Transformer** vs TabM + **Axial Nets** factorized mixing on `(time x instrument)` and `(strike x expiry)` grids
   - `m23`: Linear attention associative memory, retrieval interference & **Mamba-2 (SSD)** scalar-gated matrix state
   - `m24`: Delta rule LMS erasure to Gated DeltaNet & **KDA (Kimi Delta Attention)** — non-commutative $\operatorname{Diag}(\alpha_t)$ before Householder erasure, DPLR chunks, Kalman $\beta_t < 1$ under observation noise
   - `m25`: **Transformer history path** + snapshot dual-branch fusion — incremental $R^2$, dual early-stopping clocks, zero-init add-on fusion
   - `m26`: **Masked & denoising autoencoders** — VIME / supervised AE-MLP vs PatchTST & MAE; high-variance nuisance reconstruction trap

## Layout

| Path | Description |
| --- | --- |
| `syllabus/coverage.md` | Module ledger and recurring mathematical/experimental outcome gates. |
| `syllabus/train-queue.md` | Verified primary-author talks and offline commute reads mapped to Stages 1–6. |
| `syllabus/reviews/` | Independent syllabus & conceptual research reviews by Fable 5.2, Astra 6.2, and the 3-model synthesis. |
| `pages/` | Self-contained interactive HTML study modules (MathJax + computed inline SVGs + per-box Submit & Hint). |
| `viewer/serve_page.py` | Zero-dependency Python HTTP viewer (`127.0.0.1`), reactive submission waiter, and live SSE inline-verdict writer. |
| `assets/submit-to-tutor.js` | Shared per-box `Submit to tutor`, `Hint`, localStorage draft persistence, and live verdict renderer. |
| `lab/` | Reproducible NumPy/PyTorch lab scripts, SVG figure generators, and `download_sources.py` (21 arXiv PDFs). |

## Quickstart

```powershell
# 1. Serve an interactive study module locally (opens on http://127.0.0.1:8765/...)
python viewer/serve_page.py serve pages/session-02-jacobians-leaks-and-gates.html --port 8765

# 2. Download all 21 primary open-access arXiv papers into ./sources/ (git-ignored)
python lab/download_sources.py

# 3. Run the RNN Jacobian & leaky-unit gradient experiments
python lab/rnn_gradients.py
```
