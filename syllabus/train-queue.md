# Train Queue: Verified Talks & Commute Reads for `stateful-nets`

Curated for low-friction train/commute watching (primary authors, geometric/architectural intuition, no scratchpad required). Every YouTube URL below was verified live via oEmbed on 2026-12-06. Each entry notes **when in the course it pays off most** and **one question to listen for** (so it never turns into aimless lecture-watching).

## 1. Watch Next (Stage 1 — Recurrence & `RG-LRU`)

- **Razvan Pascanu — *Resurrecting Recurrent Neural Networks for Long Sequences* (ICARL Seminar)**
  - URL: https://www.youtube.com/watch?v=_lslO762Sm4
  - **Pairs with:** `m04-lru-rglru` (the module right after S2 Gates).
  - **Why this one:** Pascanu (author of your S2 gradient-bound paper) walks through why stripping tanh out of the recurrence, diagonalizing the transition, and adding $\sqrt{1-|\lambda|^2}$ normalization recovers S4-level long-range memory in a plain RNN (Orvieto et al.'s LRU, the direct parent of Griffin's `RG-LRU`).
  - **Listen for:** Why complex/real diagonal parameterization near $|z|=1$ needs a specific log/exponential parameterization so gradient steps don't punch outside the unit circle.

## 2. Stage 2 — Backtest Parity & Low-SNR Panel Structure

- **Two 15-min phone reads (good when train data drops out):**
  1. **John Zhu (Optiver AI Lab) — *Batch invariance in neural network backtests***
     - URL: https://www.optiver.com/in-exchange/batch-invariance-in-neural-network-backtests/
  2. **Horace He (Thinking Machines Lab) — *Defeating Nondeterminism in LLM Inference***
     - URL: https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/
  - **Pairs with:** `m08-batch-invariance`.
  - **Look for:** Why GPU kernels *are* run-to-run deterministic at fixed tensor shape, why changing batch slot/size alters reduction trees (MatMul split-K, norms, attention), and what amplifies $10^{-6}$ float drift into ~2.5% flipped trades in a path-dependent backtest.

- **Bryan Kelly — *Complexity in Factor Pricing Models* (Virtual Derivatives)** *(or shorter overview: Swedish House of Finance)*
  - Technical seminar: https://www.youtube.com/watch?v=swZsm7kH_vU
  - Shorter overview: https://www.youtube.com/watch?v=MoMm7kSLASI
  - **Pairs with:** `m06–m07` (scorers/shrinkage) and `m14-factor-mlp` / `m17-addon-nets`.
  - **Listen for:** Why heavily regularized overparameterized models outperform low-dimensional OLS when true return $R^2 < 1\%$, and the distinction between explaining cross-sectional covariance (total $R^2$) vs forecasting returns (predictive $R^2$).

## 3. Stage 3 — Optimization: Schedule-Free, Tail Averaging & Muon

- **Aaron Defazio — *Schedules & Schedule-Free Learning* (UCLA Seminar, hosted by Ernest Ryu)**
  - URL: https://www.youtube.com/watch?v=QUgi3-XuZ3g
  - **Pairs with:** `m10-tail-averaging`.
  - **Listen for:** Why learning-rate decay and Polyak-Ruppert / EMA tail averaging solve the exact same last-iterate noise problem, how Schedule-Free interpolates between momentum and primal averaging without knowing stopping step $T$, and why forgetting `.eval()` on the optimizer evaluates the noisy sequence instead of the averaged one.

- **Jeremy Bernstein — *Depths of First Order Optimization* (Cohere Labs)**
  - URL: https://www.youtube.com/watch?v=4OAiakkmKQs
  - *(15-min mechanics companion if wanted: *Muon Optimizer for Dense Linear Layer Explained*, https://www.youtube.com/watch?v=-Cto66pAUXQ )*
  - **Pairs with:** `m09-adam-adamw` & `m11-sam-muon-schedules`.
  - **Listen for:** Why Adam/Lion correspond to $\ell_\infty$ (sign) geometry on coordinates while **Muon** performs steepest descent in the **spectral (operator) norm** via 5 Newton-Schulz steps — equalizing singular values of the weight update (and think: what happens when 98% of those singular directions in finance are pure noise?).

## 4. Stage 5 — From Convolutions to S4 & Mamba

- **Albert Gu — *Structured State Space Models for Deep Sequence Modeling* (LxMLS Lecture)**
  - Lecture (with slides): https://www.youtube.com/watch?v=OpJMn8T7Z34
  - Audio-only / eyes-free interview option (*Cognitive Revolution*): https://www.youtube.com/watch?v=1zjMalKLHiA
  - **Pairs with:** `m19-tcn` & `m20-mamba1`.
  - **Listen for:** The three views of one linear system (continuous ODE, $O(1)$-step RNN recurrence, and global causal convolution kernel $K = (CB, CAB, CA^2B, \dots)$), and the exact synthetic tasks (selective copying, induction heads) where fixed-kernel LTI models fail and Mamba's input-dependent $(\Delta_t, B_t, C_t)$ succeeds.

## 5. Stage 6 — Linear Attention, Mamba-2 (SSD), Delta Rule & KDA

- **Songlin Yang (with Sasha Rush) — *Linear Attention and Beyond (Interactive Tutorial)***
  - Tutorial (conceptual + math): https://www.youtube.com/watch?v=d0HJvGSWw8A
  - Hardware/chunking companion (GPU MODE Lecture 60, optional): https://www.youtube.com/watch?v=RTJKXK5L8gw
  - **Pairs with:** `m23-linear-attn-mamba2` & `m24-deltanet-kda`.
  - **Why this one:** Songlin Yang co-authored GLA, **Gated DeltaNet** (`2412.06464`), and Flash Linear Attention — the direct foundation of Moonshot's **KDA (Kimi Linear)**.
  - **Listen for:** Why naive linear attention ($S_t = S_{t-1} + v_t k_t^\top$) suffers memory collisions once >$d_k$ keys accumulate, how the **Delta rule** ($I - \beta_t k_t k_t^\top$) acts as one online gradient-descent step to erase stale values at key $k_t$ before writing $v_t$, and how chunkwise parallelization avoids slow step-by-step Python loops.
