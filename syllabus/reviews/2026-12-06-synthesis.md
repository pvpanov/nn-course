# Three-Model Synthesis: NN Architectures, Optimization & Backtest Integrity Syllabus (2026-12-06)

- **Brief:** `syllabus/reviews/2026-12-06-syllabus-brief.md`
- **Fable 5.2 review:** `syllabus/reviews/2026-12-06-fable-review.md` (`ai ask fable`, 13m31s, uncapped)
- **Astra 6.2 review:** `syllabus/reviews/2026-12-06-astra-summary.md` + `syllabus/reviews/2026-12-06-astra-full-review.md` (`ai ask astra`, 12m37s, uncapped)
- **Lead / Synthesizer:** Gemini 4 Carbon (High) in Antigravity CLI

---

## 1. Where Fable 5.2, Astra 6.2, and Carbon Independently Converged

1. **Do not jump straight to static MLPs tomorrow while gates are fresh:** Finish today's prepared LSTM/GRU Gates module (S2 Parts 3–4), then immediately take the direct recurrence payoffs (`RG-LRU` and `GRU w/ session memory`), before pivoting to cross-sectional/tabular foundations, batching, optimization, and backtest parity.
2. **Split Mamba-1 from Mamba-2 (SSD) and keep the linear-attention bridge intact:**
   - `Mamba-1` belongs beside selective recurrence and causal convolutions (contrasting fixed FIR kernels in TCN and fixed IIR kernels $C A^j B$ in LTI SSMs against input-selective $(\Delta_t, B_t, C_t)$).
   - `Mamba-2 (SSD)` is decayed linear attention ($S_t = a_t S_{t-1} + b_t v_t^\top$) computed via block matrix multiplications rather than an associative scan; it belongs *after* Softmax Attention as the direct bridge into `Gated DeltaNet` and `KDA` ($(I - \beta_t k_t k_t^\top) D_t S_{t-1} + \beta_t k_t v_t^\top$).
3. **Unpack stuffed Stage B by strict mathematical dependencies:**
   - **Date-grouped / cross-sectional batching** must precede **Scorer nets** (uniform row sampling optimizes $\sum_t n_t L_t / \sum_t n_t$, date sampling optimizes $\sum_t L_t / D$, and intra-date correlation $\rho$ inflates batch gradient variance by $1 + (N-1)\rho$).
   - **Iterate / tail averaging** (Polyak-Ruppert, EMA, SWA, LAWA, Schedule-Free) must precede **TabM** (within-trajectory iterate averaging vs cross-adapter prediction averaging).
4. **Identical low-SNR practitioner pathologies flagged independently by both reviewers:**
   - **`add on nets`:** On ridge baseline residuals $r = y - X\hat{w}_\lambda$, $X^\top r = \lambda \hat{w}_\lambda \ne 0$; an in-sample add-on net on original features un-shrinks the regularized baseline back toward OLS and degrades out-of-sample return unless trained on out-of-time / cross-fitted baseline residuals.
   - **`MLP on rank-to-normal`:** Destroys per-date dispersion and universe support ($z_{i,t} = \Phi^{-1}(r_{i,t}/(n_t+1))$ maps $(-1,0,1)$ and $(-10,0,10)$ to identical inputs: daily IC can be $1.0$ while MSE is catastrophic and fixed trading costs cannot be cleared).
   - **`SAM` under low SNR:** On a quadratic objective, full-batch SAM does not shift the minimizer ($w_*$) under mean-zero label noise and does not fix attenuation bias under feature measurement error; minibatch SAM under noise acts as a batch-size-dependent parameter-Jacobian penalty $\propto \rho(\sigma/\sqrt{B})\,\mathrm{RMS}\|\nabla_w f\|$, and date-local perturbations ($\mathbb{E}_B \max_\delta L_B \ge \max_\delta \mathbb{E}_B L_B$) penalize cross-date gradient disagreement.
   - **`Transformer history path`:** Snapshot features already summarize history, leaving lower-SNR residuals for the sequence branch and creating two mismatched early-stopping clocks; requires snapshot-only ablation, zero-initialized residual fusion or staged add-on training, and branch dropout.

---

## 2. Disagreements & Corrections Resolved

| Point | Fable 5.2 | Astra 6.2 | Resolution Adopted |
| --- | --- | --- | --- |
| **Placement of `RG-LRU`** | Right after today's Gates (`Session 4`): descends from Orvieto et al. 2023 LRU (`arXiv:2303.06349`), needs zero S4/HiPPO theory, and closes the Pascanu gap since real diagonal $J_t \implies \rho = \sigma_{\max}$. | After TCN (`Session 18`), paired with S4 before Mamba-1. | **Fable's placement (`m04`):** RG-LRU uses *only* S2's Jacobians + today's gates, closing the RNN$\to$diagonal-gate loop immediately. S4/LTI impulse-response bridge stays right after TCN (`m20`) leading into Mamba-1 (`m21`). |
| **Placement of `Batch invariance in NN backtests`** | Mid-course (`Session 19`), arguing it needs a stateful model and a per-date model to break first. | Early (`Session 5`), arguing every subsequent model comparison relies on backtest-to-live parity. | **Hybrid (`m08`, end of Stage 2):** Because Stage 1 covers `RG-LRU` + `GRU w/ session memory` (`m04–m05`) and Stage 2 covers `Rank-to-normal + MLP` (`m06`) and `Batching + Scorer nets` (`m07`), placing Batch Invariance at `m08` gives **both** stateful + cross-sectional models to break *and* early parity discipline before optimizer/architecture comparisons. |
| **Optiver trade-flip numbers & mechanism** | Could not check web; proved mathematically that single-pass fp32 reordering ($10^{-6}$) cannot flip 2% of trades at a $1\sigma$ threshold without an **amplifier** (bf16/fp16, long recurrent state drift, near-ties, or inventory path-dependence). | Verified Optiver's exact numbers: ~0.2% between repeated batched runs, 2–3% batched vs singleton (small sample), 2.5% of trade count in long backtest when batch slot shifted. | **Teach both:** cite Optiver's exact distinguishes (0.2% vs 2.5% of trade count under path/slot shift) AND teach Fable's threshold-density + amplifier derivation ($P(\text{flip}) \approx p(\theta)\mathbb{E}|\delta|$). |
| **Corrections to brief terminology** | Flagged: (1) use LRU (`2303.06349`) not S4 HiPPO for RG-LRU; (2) "convex-hull constraint" not "softmax bottleneck"; (3) Jane Street 2021 AE-MLP is a Kaggle winner writeup, not a paper; (4) MAE reconstruction fails on martingale returns ($R^2 \approx 0$), works only on persistent states (vol/spread). | Flagged: (1) distinguish LSTM bounded finite-horizon counting when $f_t \le a < 1$; (2) KDA applies channel decay $D_t$ *before* $(I - \beta_t k_t k_t^\top)$ — factor order is non-commutative; (3) split tabular corruption/AE-MLP from temporal patch MAE (`PatchTST`, `2211.14730`). | **All adopted** into module briefs and `sources/` (added `2303.06349`, `2211.14730`, `2302.06675`). |

---

## 3. Synthesized Course Sequence (26 Modules, 45 min each, including S1–S2)

Tracked in `syllabus/coverage.md`:

- **Stage 1 — Recurrence, Gates & Stateful Session Memory (`stage-1-recurrence`, 5 modules; 2 done, 1 today, 2 left)**
  - `m01-rnn-latch` (Done 2026-11-15): Affine collapse, 1-unit tanh fixed point, BPTT Jacobian product.
  - `m02-jacobians-leaky` (Done 2026-11-16): $\rho(W)$ vs $\sigma_{\max}(W)$, Pascanu bound gap, leaky units.
  - `m03-gates-lstm-gru` (**Today**, prepared): Input-dependent forget gates, GRU convex-combination bound vs LSTM additive cell.
  - `m04-lru-rglru`: State-free gates, LRU to RG-LRU ($a_t = a^{c r_t}$, $\sqrt{1-a_t^2}$ white-noise vs AR(1) variance trap, associative scan operator, why real diagonal kills the Pascanu gap).
  - `m05-gru-session-memory`: Two-clock intraday + overnight carry, reset vs `.detach()` truncated BPTT, keying state by instrument ID vs batch slot.

- **Stage 2 — Cross-Sectional Foundations, Batching & Backtest Parity (`stage-2-panel-parity`, 3 modules)**
  - `m06-rank-normal-mlp`: Rank-to-normal $\Phi^{-1}(r/(n_t+1))$ invariance & dispersion/universe destruction + plain snapshot MLP (*Lab: unlearnable spread, IC = 1 vs MSE = 13.5*).
  - `m07-batching-scorer`: Row vs date-grouped vs multi-date batching, intra-date design effect $1+(N-1)\rho$, daily IC / ranking / utility losses, and unidentified scale in **Scorer nets**.
  - `m08-batch-invariance`: GPU split-K / reduction-order batch non-invariance (Optiver & Horace He), threshold flip rate & amplifiers, BatchNorm on date batches, and the NaN / singleton-vs-batched parity harness.

- **Stage 3 — Optimization, Weight Updates & Generalization under Low SNR (`stage-3-optimization`, 4 modules)**
  - `m09-adam-adamw`: Noise-dominated updates ($\eta \propto \sqrt{B}$), Adam stationary noise ball ($\propto \lambda_j^{-1/2}$) vs SGD, decoupled weight decay equilibrium $\sqrt{\eta/(2\lambda)}$, and $\beta_2$ crash-day blackout (*Lab: Adam noise ball*).
  - `m10-tail-averaging`: Polyak-Ruppert, EMA under iterate autocorrelation vs drift lag, SWA, LAWA, and **Schedule-Free AdamW** (eval-mode switch & avoiding double averaging).
  - `m11-sam-muon-schedules`: **SAM / ASAM** (exact quadratic envelope, noisy minibatch Jacobian penalty, date-local vs pooled perturbations) + **Muon / Lion** polar-factor & sign updates on rank-skewed gradients + warmup/cosine/heavy-tail Huber losses.

- **Stage 4 — Tabular Deep Learning & Modular Composition (`stage-4-tabular-modular`, 6 modules)**
  - `m12-resmlp-embeddings`: Gorishniy ResNet-like tabular blocks + piecewise-linear / periodic numerical embeddings (`2203.05556`) vs rank-to-normal; LayerNorm vs BatchNorm.
  - `m13-tabm`: **TabM** (`2410.24210`) rank-1 adapter / BatchEnsemble weight sharing; cross-member prediction averaging vs `m10` weight averaging.
  - `m14-factor-mlp`: Conditional factor MLP $\hat{y}_{i,t+h} = \beta_\theta(x_{i,t})^\top \mathbb{E}_t[f_{t+h}]$, rotational indeterminacy, and the contemporaneous factor look-ahead trap (total $R^2$ vs predictive $R^2$).
  - `m15-multi-horizon-mlp`: Shared-trunk multi-horizon heads, overlapping increment covariance $\sigma^2\min(h,k)$, GLS equivalence to independent increment heads, and purge gaps.
  - `m16-gate-nets`: Feature gating (GLU), Mixture-of-Experts router collapse/starvation at low SNR, and abstention / trade-or-pass gates.
  - `m17-addon-nets`: Frozen baseline + residual **Add-on net** ($X^\top r = \lambda \hat{w}_\lambda$ shrinkage-reversal pathology, out-of-time / cross-fitted residuals, shrinkage weight $\nu$).

- **Stage 5 — Convolutions & Selective State Spaces (`stage-5-conv-ssm`, 3 modules)**
  - `m18-conv-nets`: 1D/2D convolutions, translation equivariance, $1\times 1$ channel mixing, structured `(strike, expiry)` surface & order-book pitfalls (boundary padding & inhomogeneous moneyness).
  - `m19-tcn`: Causal padding, exponentially dilated receptive fields, Bai et al. residual **TCN** blocks vs WaveNet gated convs (FIR memory).
  - `m20-mamba1`: LTI continuous-to-discrete ZOH bridge (FIR vs IIR kernel $C A^j B$) $\to$ **Mamba-1** (`2312.00752`) selective $(\Delta_t, B_t, C_t)$, exact ZOH vs Euler injection, elapsed-time $\Delta\tau$ on irregular market clocks, and oscillation limits of real positive decays.

- **Stage 6 — Attention, Panel Transformers, KDA & Self-Supervision (`stage-6-attention-kda-mae`, 6 modules)**
  - `m21-attention-transformers`: Softmax QKV as data-dependent kernel smoother, convex-hull bound, causal masks, pre-norm residual stream, RoPE/ALiBi on irregular timestamps, score dilution under noise.
  - `m22-ft-axial`: **FT-Transformer** (`2106.11959`) vs `TabM`/ResMLP cost & overfitting profile + **Axial Nets** (`1912.12180`) factorized mixing along `time × instrument` or `strike × expiry`.
  - `m23-linear-attn-mamba2`: Linear attention associative memory ($S_t = S_{t-1} + v_t k_t^\top$), retrieval interference, and **Mamba-2 / SSD** (`2405.21060`) scalar-gated matrix state & chunkwise matmul decomposition.
  - `m24-deltanet-kda`: Delta rule LMS erasure $\to$ Gated DeltaNet (`2412.06464`) $\to$ **KDA / Kimi Linear** (`2510.26692`): non-commutative channel decay $D_t$ before $(I-\beta_t k_t k_t^\top)$, DPLR chunk parallelization, Kalman-gain $\beta_t < 1$ under observation noise, and 3:1 hybrid design.
  - `m25-history-path`: Dual-branch **Transformer history path** + snapshot fusion (population incremental value $\mathbb{E}[(\mathbb{E}[Y|X,H]-\mathbb{E}[Y|X])^2]$, branch starvation/overfitting lab, staged zero-init fusion).
  - `m26-masked-autoencoders`: Tabular denoising / corruption-mask **VIME** & supervised **AE-MLP** vs temporal patch **MAE / PatchTST** (`2111.06377`, `2211.14730`) — why high-variance nuisance factors dominate unsupervised reconstruction and when auxiliary/persistent-target masking helps.

---

## 4. Ongoing Multi-Model Workflow Per Module Prep

1. **Conceptual & Question Design (`Carbon` + `Astra 6.2` / `Fable 5.2`):**
   - Draft module capability, running financial example, and `Checks:` stems from the local primary source PDF in `sources/` + this synthesis's analytical results.
   - Consult `ai ask astra` or `ai ask fable` only when a module introduces a non-trivial new proof/counterexample beyond what is already derived in the two 2026-12-06 review files.
2. **Toy PyTorch Lab, SVG Figures & Page Build (`Carbon` / `Opus 5.5` + `ds`):**
   - Run 30–80 line PyTorch script in `.venv` (CPU/GPU-guarded) so every number on the page and in the key is measured, never guessed; generate light/dark inline SVGs; run `check_page.py --review` (`ai ask ds` factual audit) + `render_check.py`.
3. **Cold Reader Gate (`Astra 6.2` via `test_student.py`, hard cap $\le 3$ rounds):**
   - Blind solve + `DECODE` / `IMPORTED-GIVENS` + key comparison before marking `ready`.
4. **Live Slot Delivery:**
   - Either in `agy` / Codex via `serve_page.py serve` + `serve_page.py wait` (`127.0.0.1` live Submit & inline verdicts), or in Claude Code via `hosted Claude artifacts`.
