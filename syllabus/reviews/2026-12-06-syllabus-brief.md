# Independent Syllabus & Conceptual Research Review: Neural Network Architectures & Optimization for Low-SNR Panel / Time-Series Modeling

You are asked for an independent, critical, mathematically rigorous review of a self-study course design. Do not be polite about weak ordering, redundant splits, vague scope, or citations that overclaim. Do not set any length limit on your response.

## 1. Learner & Course Contract (no personal details)

- **Target domain:** Noisy, non-stationary financial panel and time-series prediction (e.g. volatility-normalized multi-horizon forward returns, using engineered time-series/cross-sectional statistics and sequence histories). Strong mathematical/statistical maturity; wants zero hand-holding on standard ML/calculus basics, exact mathematical definitions alongside intuition, concrete mechanisms, expressive boundaries, low-SNR failure modes, and compact (~30-80 line) PyTorch pitfall experiments. Explicit exclusion: writing custom low-level CUDA/Triton kernels (wants the algorithmic/numerical mechanics of why kernels behave as they do, e.g. split-K batch non-invariance or associative parallel scans, not kernel engineering).
- **Format:** 45-minute interactive web-page modules built from primary sources (papers/textbook chapters), with SVG figures, worked numerical traces, mathematical construction/refutation check questions, and FSRS spaced-review items.
- **Already completed in this course (`stateful-nets`):**
  1. Affine collapse diagnostic; 1-unit $\tanh$ latch fixed point ($x = \tanh(wx)$) and loss of shock age; BPTT $k$-step Jacobian product.
  2. Spectral radius $\rho(W)$ vs operator 2-norm $\sigma_{\max}(W)$ on finite-lag products (why Pascanu's bound $\sigma_{\max}(W)^k \gamma^k$ sits 13+ orders above measured random $\tanh$ RNN norms); leaky units $h_t = \alpha h_{t-1} + (1-\alpha)\tanh(\dots)$.
  3. **Running today (already prepared, 45 min):** Goodfellow 10.10 gates — input-dependent forget gates, 1-gate convex-combination bound in GRU ($|h_t| \le 1$, cannot count unboundedly) vs 2-gate additive state in LSTM ($s_t = f_t s_{t-1} + g_t c_t$).

## 2. Full Set of 24 Topics Requested by the Learner

**Feedforward, Tabular & General Modeling Patterns:**
1. `MLP on rank-to-normal` (cross-sectional empirical rank $\to \Phi^{-1}(r/(N+1))$ preprocessing fed into MLPs)
2. `MLP: regular, residual, factor, multi-horizon` (standard vs Gorishniy ResNet-like tabular blocks & numerical embeddings; conditional factor structure $\hat{y}_{i,t} = \beta_\theta(x_{i,t})^\top f_t$ or low-rank bottleneck; shared-trunk multi-horizon heads & overlapping-horizon error covariance)
3. `TabM` (Gorishniy et al., ICLR 2025, `arXiv:2410.24210` — rank-1 adapter / BatchEnsemble implicit $k$-submodel ensembling + PLR/periodic numerical embeddings)
4. `gate nets` (regime/feature gating $g(x)\odot f(x)$, GLU, soft MoE / expert routing, or trade/pass gating)
5. `scorer nets` (shared-weight cross-sectional per-instrument scoring head $x_{i,t} \mapsto s_{i,t}$ trained with cross-sectional IC / ranking / portfolio utility losses)
6. `add on nets` (stagewise residual/additive network trained on $y - \hat{y}_{\text{base}}$ with a frozen linear/GBDT/pricing baseline, plus shrinkage/collinearity interactions)

**Optimization, Batching, Regularization & Backtest Integrity:**
7. `various weight update schemes` (SGD+momentum $\to$ Adam vs decoupled AdamW [Loshchilov & Hutter 2019], plus modern relevant updates: Lion, Muon / Newton-Schulz orthogonalized momentum, Schedule-Free AdamW [Defazio et al. 2024], gradient clipping & LR schedules)
8. `Sharpness-Aware Minimization (SAM)` (Foret et al. 2021 `arXiv:2010.01412`, ASAM — $\min_w \max_{\|\epsilon\|\le \rho} L(w+\epsilon)$, flat minima vs noisy labels, 2x step cost)
9. `tail averaging` (Polyak-Ruppert, Stochastic Weight Averaging [SWA], EMA, LAWA, and how iterate averaging interacts with Schedule-Free / cosine decay in high-noise regression)
10. `different batching techniques` (i.i.d. shuffled mini-batches vs cross-sectional date/timestamp-grouped batches for ranking/IC losses, stateful sequence chunking / truncated BPTT, regime/volatility-stratified batching, batch-size gradient noise scale)
11. `batch invariance in NN backtests` (both (a) GPU kernel batch-size non-invariance — Optiver AI Lab's John Zhu writeup & Horace He's 2025 *Defeating Nondeterminism in LLM Inference*: why changing batch size or adding instruments alters GEMM/norm/attention reduction order and flips ~2-3% of discrete trade decisions; and (b) statistical/pipeline batch leaks: BatchNorm, cross-batch padding, batched historical eval vs single-tick live inference parity)

**Convolutions & Grid/Temporal Mixing:**
12. `Convolutional Nets` (1D/2D convolutions, locality & translation equivariance, $1\times 1$ channel mixing, 2D convs on structured surfaces like `(strike, expiry)` or order books)
13. `temporal convolution` & `tcn` (causal padding, exponentially dilated receptive fields, Bai et al. 2018 residual TCN blocks vs gated WaveNet/ModernTCN convs)

**Stateful Sequence Models & Linear/Selective SSMs:**
14. `GRU w/ session memory` (intraday step-by-step GRU with session/overnight boundary resets + cross-session summary state carry)
15. `RG-LRU` (De et al. 2024 Griffin/Hawk `arXiv:2402.19427`: real diagonal recurrence, input-dependent $a^{c r_t}$ root-gate, $\sqrt{1-a_t^2}$ variance-preserving input scale, plus brief S4 linear-SSM prerequisite bridge)
16. `mamba` (Gu & Dao 2023/2024 Mamba-1 & Mamba-2 SSD: selective $\Delta_t, B_t, C_t$, ZOH discretization, parallel associative scan)

**Attention, Transformers, Linear/Delta Attention & Self-Supervision:**
17. `Attention` & `Transformers` (scaled dot-product QKV, softmax bottleneck, RoPE/ALiBi/causal masking, pre-norm residual stream)
18. `FT-Transformer` (Gorishniy et al. 2021 `arXiv:2106.11959`: feature tokenization + cross-feature self-attention, contrasted head-to-head with `TabM` and residual MLPs)
19. `Axial Nets` (Ho et al. 2019 `arXiv:1912.12180` + axial MLP/attention mixing along orthogonal axes such as `time x instrument` or `strike x expiry` vs flattened $O((NT)^2)$ attention and 2D CNNs)
20. `Transformer history path` (dual-branch architecture fusing a causal Transformer over lookback sequence tokens with a snapshot MLP/TabM path on current cross-sectional features)
21. `KDA` — Kimi Delta Attention (Moonshot *Kimi Linear*, `arXiv:2510.26692`, building on Gated DeltaNet `arXiv:2412.06464`: linear attention $S_t = S_{t-1} + v_t k_t^\top \to$ Delta rule erasure $(I - \beta_t k_t k_t^\top) \to$ KDA's fine-grained per-channel diagonal decay $\operatorname{Diag}(\alpha_t)$ + specialized DPLR transition + 3:1 hybrid full/linear attention)
22. `masked autoencoder` (both tabular feature-masking / denoising / supervised autoencoders [e.g. Jane Street AE-MLP, VIME] and Transformer asymmetric patch/time-series MAE [He et al. 2022] under low SNR)

## 3. Draft Sequence to Attack

- **Session 2 (today, already built):** LSTM vs GRU gates (finishes initial recurrence foundation).
- **Stage A — Tabular Feedforward & Modular Patterns:** `MLP on rank-to-normal` $\to$ `MLP (regular, residual, factor, multi-horizon)` $\to$ `TabM` $\to$ `scorer nets`, `gate nets`, `add on nets`.
- **Stage B — Optimization, Batching & Backtest Integrity under Low SNR:** `weight update schemes (Adam, AdamW, Muon, Schedule-Free)` $\to$ `SAM + tail averaging (EMA/SWA)` $\to$ `different batching techniques` $\to$ `batch invariance in NN backtests`.
- **Stage C — Convolutions:** `Convolutional Nets` $\to$ `temporal convolution / TCN`.
- **Stage D — Stateful Sequence & Selective SSMs:** `GRU w/ session memory` $\to$ `S4 bridge + RG-LRU` $\to$ `Mamba (1 & 2)`.
- **Stage E — Softmax Attention, Panel/Tabular Transformers & Delta Linear Attention:** `Attention & Transformers` $\to$ `FT-Transformer` $\to$ `Axial Nets` $\to$ `Transformer history path` $\to$ `KDA (Kimi Delta Attention)`.
- **Stage F — Self-Supervised Representation Learning:** `masked autoencoder` (tabular AE-MLP/denoising AE vs Transformer patch MAE, and when reconstruction pretraining hurts low-SNR targets).

## 4. Questions for Your Review

1. **Sequence & Module Grouping:** Attack the 6-stage order above. Notice the learner is finishing LSTM/GRU gates today: should Stage D (`GRU w/ session memory` $\to$ `RG-LRU` $\to$ `Mamba`) come *immediately* after today while recurrence/Jacobians are hot in working memory, or is pivoting to Stage A+B (Tabular MLPs + Optimization/Batching/Batch Invariance) better so optimization & backtest hygiene precede sequence training labs? Propose a concrete session-by-session module list (roughly how many 45-min sessions, and exact groupings so no session is stuffed or fragmented).
2. **Optimization & Batching in Low-SNR Finance (the 4 newly added topics):** Critically evaluate `Adam/AdamW/Muon/Schedule-Free`, `SAM`, `tail averaging (EMA/SWA)`, and `batching techniques` specifically for **low-SNR, non-stationary, heavy-tailed tabular/panel regression** (not CIFAR-10 or LLM pretraining!). Which LLM/vision claims fail or reverse in finance? How do `cross-sectional date-grouped batching`, `AdamW` effective step size, `SAM` under label noise vs feature noise, `EMA/SWA` iterate averaging, and `batch invariance` interact?
3. **Practitioner / Non-Standard Patterns:** For `MLP on rank-to-normal`, `factor MLP`, `multi-horizon MLP`, `scorer nets`, `gate nets`, `add on nets`, `GRU w/ session memory`, and `Transformer history path`, state the sharpest mathematical formulation and the #1 silent failure mode / pathology of each (e.g., what `rank-to-normal` destroys when cross-sectional dispersion or universe composition changes; why naive joint training of a snapshot path + `Transformer history path` causes the history branch to overfit while the snapshot branch starves or vice versa; when an `add-on net` refits noise orthogonal to a regularized base model).
4. **Modern Sequence / Linear Attention Spine (`RG-LRU` $\to$ `Mamba` $\to$ `KDA`):** Give the cleanest unified mathematical notation (`S_t` / `h_t` update equations) that lets the learner see `GRU`, `RG-LRU`, `Mamba-2 (SSD)`, `Gated DeltaNet`, and `KDA` as points in one design space (state shape, transition matrix structure: scalar vs diagonal vs DPLR, input selectivity, parallel scan / chunkwise cost), and note any subtle caveats in applying `Mamba` or `KDA` to noisy continuous financial series rather than discrete tokens.
5. **High-Leverage Toy Labs & Check Questions:** Propose the 5-6 highest-signal 50-line PyTorch pitfall experiments and 5-6 mathematical construction/refutation check questions across the syllabus where naive intuition predicts the wrong outcome.
