# stateful-nets: unified NN architectures, optimization & backtest integrity ledger

Updated: 2026-12-10
Applies-from: 2026-12-07
Theme: stage-1-recurrence
Theme-started: 2026-11-14
Theme-length: 5

Course synthesis & module specs: `reviews/2026-12-06-synthesis.md` (from independent reviews by Fable 5.2, Astra 6.2, and Gemini 4 Carbon on 2026-12-06).
Ordered by mathematical prerequisites (no `Pick-from` random draw). Each session stamps its completed `mNN-*` module row plus the recurring `outcome` rows it exercised:
`python <learn-skill>/scripts/learn.py coverage stateful-nets --done <ids> --date <YYYY-MM-DD>`

## Recurring outcome gates (checked by `prep-check` from `Applies-from`)

| id | kind | every | last | n | line |
| --- | --- | --- | --- | --- | --- |
| `math-construct` | outcome | 1 | 2026-12-10 | 3 | Construct parameters/inputs or prove impossibility in exact math terms |
| `low-snr-failure` | outcome | 2 | 2026-11-16 | 1 | Diagnose where the mechanism breaks under low SNR, heavy tails, drift or universe shifts |
| `pitfall-lab` | outcome | 2 | 2026-11-16 | 1 | Predict outcome before seeing a measured PyTorch/NumPy pitfall experiment |
| `parity-ablation` | format | 4 | never | 0 | Ablation against simpler baseline or batched-vs-streaming parity check |

## Syllabus modules (`stage-1` through `stage-6`, 45 min each)

| id | kind | every | last | n | line |
| --- | --- | --- | --- | --- | --- |
| `m01-rnn-latch` | module | - | 2026-11-15 | 1 | Stage 1: Affine collapse, 1-unit tanh latch fixed point, BPTT Jacobian product |
| `m02-jacobians-leaky` | module | - | 2026-11-16 | 1 | Stage 1: Spectral radius vs 2-norm, Pascanu bound gap, leaky units |
| `m03-gates-lstm-gru` | module | - | 2026-12-10 | 1 | Stage 1: Forget gates (Goodfellow 10.10), 1-gate GRU convex hull vs 2-gate LSTM cell |
| `m04-lru-rglru` | module | - | never | 0 | Stage 1: State-free gates, LRU (2303.06349) to RG-LRU (2402.19427), root gate, sqrt(1-a^2) AR(1) trap, associative scan |
| `m05-gru-session-memory` | module | - | never | 0 | Stage 1: Intraday GRU + overnight session carry, reset vs detach TBTT, instrument-keyed vs slot-keyed state |
| `m06-rank-normal-mlp` | module | - | never | 0 | Stage 2: Rank-to-normal copula transform + plain snapshot MLP; dispersion & universe-shift loss (Lab: IC=1, MSE=13.5) |
| `m07-batching-scorer` | module | - | never | 0 | Stage 2: Row vs date-grouped vs multi-date batching, design effect 1+(N-1)rho, daily IC/ranking losses & Scorer nets |
| `m08-batch-invariance` | module | - | never | 0 | Stage 2: Batch invariance in NN backtests — GPU split-K/reduction flips & amplifiers (Optiver, Horace He) + BatchNorm/padding parity harness |
| `m09-adam-adamw` | module | - | never | 0 | Stage 3: SGD/momentum to Adam & AdamW (1711.05101) under noise — noise ball, sqrt(B) scaling, wd equilibrium, beta2 crash blackout |
| `m10-tail-averaging` | module | - | never | 0 | Stage 3: Tail averaging — Polyak-Ruppert, EMA autocorrelation vs drift lag, SWA (1803.05407), LAWA, Schedule-Free AdamW (2405.15682) |
| `m11-sam-muon-schedules` | module | - | never | 0 | Stage 3: SAM/ASAM (2010.01412) noisy Jacobian penalty & date-local perturbations + Muon/Lion (2302.06675) + schedules & Huber loss |
| `m12-resmlp-embeddings` | module | - | never | 0 | Stage 4: Residual MLP (2106.11959) + piecewise-linear & periodic numerical embeddings (2203.05556); LayerNorm vs BatchNorm |
| `m13-tabm` | module | - | never | 0 | Stage 4: TabM (2410.24210) rank-1 BatchEnsemble weight sharing; prediction averaging vs iterate weight averaging |
| `m14-factor-mlp` | module | - | never | 0 | Stage 4: Conditional Factor MLP beta(x)' E_t[f_{t+h}], rotational indeterminacy, contemporaneous factor look-ahead trap |
| `m15-multi-horizon-mlp` | module | - | never | 0 | Stage 4: Multi-horizon MLP heads, overlapping increment covariance min(h,k), GLS increment decomposition & purge gaps |
| `m16-gate-nets` | module | - | never | 0 | Stage 4: Gate nets — GLU feature gating, MoE router collapse/starvation at low SNR, trade-or-pass abstention gates |
| `m17-addon-nets` | module | - | never | 0 | Stage 4: Add-on nets on frozen baselines — X'r = lambda*w shrinkage-reversal toward OLS, out-of-time cross-fitting |
| `m18-conv-nets` | module | - | never | 0 | Stage 5: Convolutional Nets — locality, translation equivariance, 1x1 channel mixing, 2D (strike, expiry) & LOB boundary pitfalls |
| `m19-tcn` | module | - | never | 0 | Stage 5: Temporal Convolution & TCN (1803.01271) — causal padding, dilated receptive fields, residual TCN vs gated WaveNet (FIR) |
| `m20-mamba1` | module | - | never | 0 | Stage 5: LTI ZOH bridge (2111.00396, FIR vs IIR) to Mamba-1 (2312.00752) — selective Delta/B/C, market-clock gaps, real-decay oscillation bound |
| `m21-attention-transformers` | module | - | never | 0 | Stage 6: Softmax Attention & pre-norm Transformers (1706.03762, RoPE 2104.09864) — convex-hull bound, causal masks, low-SNR score dilution |
| `m22-ft-axial` | module | - | never | 0 | Stage 6: FT-Transformer (2106.11959) vs TabM + Axial Nets (1912.12180) on (time x instrument) and (strike x expiry) grids |
| `m23-linear-attn-mamba2` | module | - | never | 0 | Stage 6: Linear attention associative memory, retrieval interference & Mamba-2 SSD (2405.21060) scalar-gated matrix state |
| `m24-deltanet-kda` | module | - | never | 0 | Stage 6: Delta rule LMS erasure to Gated DeltaNet (2412.06464) & KDA / Kimi Linear (2510.26692) — Diag(alpha) before Householder, DPLR chunks, beta<1 under noise |
| `m25-history-path` | module | - | never | 0 | Stage 6: Transformer history path + snapshot dual-branch fusion — incremental R^2, dual early-stopping clocks, zero-init add-on fusion |
| `m26-masked-autoencoders` | module | - | never | 0 | Stage 6: Masked & denoising autoencoders — VIME / supervised AE-MLP vs PatchTST (2211.14730) & MAE (2111.06377); high-variance nuisance trap |
