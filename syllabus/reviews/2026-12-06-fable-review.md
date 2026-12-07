# Review of the neural-net syllabus brief

Brief reviewed: 2026-12-06-syllabus-brief.md

**Verdict.** The topic set is sound; the staging is not. There are three structural defects:

1. **The linear-recurrence spine is cut in two.** Mamba-2 is scheduled before the attention it is dual to, and KDA sits a stage away from RG-LRU and Mamba.
2. **Five bullets are two or three sessions each.** These are topic 2, topic 7, "scorer, gate, add on", "SAM + tail averaging" and "Mamba 1 & 2". The honest count is 28 further sessions, not the roughly 19 the draft implies.
3. **Stage B is ordered as a list, not by dependency.** Averaging should precede TabM, batching should precede scorer nets, truncated BPTT belongs with the session-memory GRU, and batch invariance needs a stateful model and a cross-sectional loss to break first.

**What I could not check.** I had no web access in this session, so every citation is from memory. All derivations below are mine, done on paper, and none of the lab outcomes were run. I mark the items I am least sure of as "unverified".

## Errors and overclaims in the brief

- **"S4 bridge" for RG-LRU is the wrong bridge.** RG-LRU descends from the LRU (Orvieto et al. 2023, `arXiv:2303.06349`): a diagonal linear recurrence with a $\sqrt{1-|\lambda|^2}$ input normalisation. S4's HiPPO machinery is not needed for it. The zero-order-hold step Mamba needs comes from S4D (the diagonal variant), and ten minutes of that inside the Mamba-1 session is enough.
- **"Softmax bottleneck" is the wrong term in topic 17.** That name belongs to Yang et al. 2018, a rank limit on the output softmax of a language model, which is irrelevant to regression. What the module wants is the convex-hull constraint: attention weights sum to one, so the output lies in the hull of the values. That is the same bound the learner meets today for the GRU.
- **"Jane Street AE-MLP" is a misattribution.** It is a winning solution from the 2021 Jane Street Kaggle competition (supervised autoencoder plus MLP), not a Jane Street method and not a paper. Cite it as a competition write-up.
- **"He et al. 2022" does not support masked pretraining on returns.** The image MAE works because 75% of patches are redundant given the rest. Returns are close to a martingale difference sequence, so the achievable reconstruction $R^2$ is about zero. The pretext task is learnable only for persistent series (volatility, volume, spread).
- **TabM embeddings (unverified).** I recall the strongest TabM variant using piecewise-linear embeddings, not PLR/periodic ones; both come from Gorishniy et al. 2022 (`arXiv:2203.05556`), a different paper from the 2021 ResNet/FT-Transformer one. Check before building.
- **Mamba-2 does not use an associative scan.** Its algorithm is the SSD block decomposition, built from matrix multiplications. The scan belongs to Mamba-1, and I recall the released Mamba-1 kernel being a sequential fused scan, with the parallel scan only described in the paper (unverified).
- **The "2–3% of trade decisions flip" figure cannot come from reduction order alone.** I could not verify the Optiver/John Zhu write-up at all. If a score $s$ has density $p$ at threshold $\theta$ and the numerical perturbation is $\delta$, the flip probability is about $p(\theta)\,\mathbb{E}|\delta|$. For a standard-normal score with a threshold at $1\sigma$, 2% flips needs $\mathbb{E}|\delta| \approx 0.08\sigma$. Single-pass float32 reordering gives $10^{-6}$ to $10^{-5}$ relative error, four orders too small. The figure needs an amplifier: bf16/fp16 autocast, a recurrent state run for thousands of steps, near-ties, or path dependence (one flipped trade changes inventory and every later decision). The module should teach the amplifier and not cite the number.
- **Numbering is inconsistent.** Section 1 lists today's module as the third; section 3 calls it "Session 2". I number today as 3 below.

## 1. Sequence and grouping

**Do neither of the two options as posed.** Take two more recurrence sessions now, then pivot to tabular and optimisation, and defer Mamba until after attention.

- **RG-LRU belongs next.** It needs only today's gates and session 2's Jacobians, and it closes that arc: for a real diagonal recurrence the $k$-step Jacobian is exactly $\prod a_t$, so $\rho = \sigma_{\max}$ and the Pascanu gap vanishes.
- **The session-memory GRU belongs right after it.** It is the one Stage D topic the learner would deploy as is, and it reuses RG-LRU's idea of decay as $\exp(-\text{rate} \times \text{elapsed})$ for the overnight gap.
- **Mamba does not belong now.** Mamba-2 is decayed linear attention; teaching it before attention means teaching it twice.
- **"Hot in working memory" is a weak argument for the rest.** FSRS exists to keep recurrence alive across a gap. The real saving is construction cost, and that applies only to the two sessions that build directly on today's equations.
- **"Optimisation hygiene before sequence labs" is also weak.** Toy sequence labs do not need AdamW theory. The dependency runs the other way: the batch-invariance module needs a stateful model to break.

**Proposed list (28 new sessions, 4 to 31).**

| # | Module | Contents | Why here |
|---|---|---|---|
| 4 | LRU to RG-LRU | GRU with state-free gates (minGRU); $a_t = a^{c r_t}$ as a learned clock; $(1-a)$ versus $\sqrt{1-a^2}$ write; scan operator | Needs only sessions 2–3 |
| 5 | GRU with session memory | Two-clock formulation; reset, learned init, carry; truncated BPTT and stateful chunking (moved from topic 10); train/live state mismatch | Applies gates while fresh |
| 6 | Rank-to-normal + plain MLP | What the transform is invariant to, hence what it destroys | Starts the tabular block |
| 7 | Residual MLP + numerical embeddings | Gorishniy 2021 block; piecewise-linear and periodic embeddings; BatchNorm versus LayerNorm | Embeddings are the alternative to session 6's transform |
| 8 | Adam and AdamW under noise | Noise-dominated update, stationary noise ball, $\beta_2$ as a clipping knob, $\epsilon$, $1/(\eta\lambda)$ | Everything later trains with it |
| 9 | Lion, Muon, LR schedules | Sign and orthogonalised momentum | Split out of stuffed topic 7 |
| 10 | Iterate averaging | Polyak–Ruppert, tail, EMA, SWA, LAWA, Schedule-Free; equivalence with LR decay | Schedule-Free is an averaging method |
| 11 | SAM and ASAM | What it penalises under squared loss and noise | Lowest priority in the block |
| 12 | TabM | BatchEnsemble; prediction averaging versus weight averaging | Follows averaging |
| 13 | Factor MLP | Conditional betas, rotation, total versus predictive $R^2$ | Split from topic 2 |
| 14 | Multi-horizon MLP | Overlap covariance, increment heads, purging | Split from topic 2 |
| 15 | Batching | Shuffled, date-grouped, multi-date; design effect; stratification | Precedes per-date losses |
| 16 | Scorer nets | IC, ranking and utility losses | Needs date batches |
| 17 | Gate nets | GLU, mixture of experts, trade/pass | Own session |
| 18 | Add-on nets | Stagewise residual on a frozen base | Own session |
| 19 | Batch invariance | Numerics and pipeline parity | Has stateful and per-date models to break |
| 20 | Convolutions | Equivariance, $1\times1$, (strike, expiry) grids | |
| 21 | TCN | Causal padding, dilation, FIR versus IIR | |
| 22 | Attention mechanism | Kernel smoother, convex hull, causal mask, dilution under noise | |
| 23 | Transformer block | Pre-norm residual stream; RoPE/ALiBi on irregular timestamps | |
| 24 | FT-Transformer | Against TabM and the residual MLP | Needs 7, 12, 23 |
| 25 | Axial mixing | time × instrument, strike × expiry | |
| 26 | Linear attention and the delta rule | Associative memory, interference, LMS | The missing bridge |
| 27 | Mamba-1 | Selective diagonal SSM, zero-order hold, associative scan | Opens with RG-LRU recall |
| 28 | Mamba-2 / SSD | Scalar transition, matrix state, chunkwise algorithm | |
| 29 | Gated DeltaNet to KDA | Householder-like transitions, DPLR, per-channel decay | |
| 30 | Transformer history path | Dual-branch fusion with any history encoder | All encoders now available |
| 31 | Masked and denoising autoencoders | Tabular and patch variants under low SNR | |

**If 28 is too many, cut in this order to reach 22:**

1. Fold SAM into session 10 as a 15-minute segment.
2. Drop Lion and keep Muon as a lab only.
3. Merge Mamba-1 into Mamba-2, since RG-LRU already taught the selective diagonal idea.
4. Merge axial mixing into FT-Transformer.
5. Merge the two attention sessions.
6. Merge convolutions into TCN.

**Two gaps in the 24 topics.** There is no topic on loss choice under heavy tails (Huber, Student-t), and none on model selection under noise (seed variance, early stopping as selection on a noisy curve, purged walk-forward). I would not add sessions; give each ten minutes inside sessions 8, 10 and 14.

## 2. Optimisation and batching in low-SNR panel regression

**The governing fact.** Per-coordinate gradients are $g = \mu + n$ with $|\mu| \ll \sigma$. Error is dominated by variance, so anything that reduces variance (averaging, ensembling, larger batches) pays, and anything that speeds up fitting the training loss mostly speeds up fitting noise.

### Adam and AdamW

In the noise-dominated regime $\sqrt{v} \approx \sigma$, so the update is $\eta(\mu/\sigma + \xi)$ with $\xi$ of unit scale. Five consequences follow, all derived here and not measured:

- **Loss scale is irrelevant.** Multiplying the loss by a constant changes nothing, apart from $\epsilon$. Per-horizon loss weights therefore do not change a head's own updates, only the mixture the shared trunk sees.
- **Batch scaling is $\sqrt{B}$, not linear.** The drift per step is $\eta\sqrt{B}\,\mu/\sigma_1$, so the right rule is $\eta \propto \sqrt{B}$ (Malladi et al. 2022).
- **The noise ball has a different shape from SGD's.** For a coordinate with curvature $\lambda_j$ and label noise $\sigma$, the stationary weight variance is about $\eta\sigma/(2\sqrt{\lambda_j B})$ under Adam, against $\eta\sigma^2/(2B)$ under SGD. Adam's ball scales with $\sigma$ and $1/\sqrt{B}$, and it grows without bound as curvature falls: low-variance or rarely active inputs get weights that random-walk at $\eta$ per step.
- **Decoupled weight decay is what bounds those flat directions.** The equilibrium RMS is $\sqrt{\eta/(2\lambda_{wd})}$, which is 0.22 at PyTorch's defaults ($\eta = 10^{-3}$, $\lambda_{wd} = 10^{-2}$). The time constant $1/(\eta\lambda_{wd})$ steps is the model's memory, which matters when training runs in chronological order.
- **$\beta_2$ is a robustness knob.** One outlier gradient moves a weight by at most about $\eta/\sqrt{1-\beta_2}$ in total: $31.6\eta$ at 0.999, $10\eta$ at 0.99. Afterwards the inflated $v$ cuts the effective step: an outlier 1000 times typical size cuts it about 30-fold and takes roughly 6,900 steps to recover.

### Batching

- **Date-grouped batches carry a design effect.** If per-sample gradients on one date have intra-date correlation $\rho$, a batch of $N$ instruments from one date has $1 + (N-1)\rho$ times the gradient variance of a shuffled batch of the same size. With $N = 3000$ and $\rho = 0.01$ that is 31. The effective sample size is the number of dates.
- **The useful batch is several full dates.** It averages the between-date noise, and it is what Sharpe-type losses need anyway.
- **Date batches concentrate outliers.** A crash day arrives as one aligned gradient instead of being diluted across batches. With $\beta_2 = 0.999$ that produces the blackout above, lasting an epoch or more on daily data.
- **BatchNorm on date batches is cross-sectional standardisation in training only.** It removes every date-level feature and each date's dispersion in train mode, and restores them through running statistics at evaluation. Use LayerNorm or no normalisation.

### Averaging

This is the highest-value topic in the stage, because it attacks the variance term directly.

- **The window must exceed the iterate autocorrelation time.** If iterates along a direction are AR(1) with coefficient $\phi = 1 - \eta\kappa$, an EMA with decay $\beta$ reduces variance by $\frac{(1-\beta)(1+\beta\phi)}{(1+\beta)(1-\beta\phi)}$. With $\beta = \phi = 0.999$ that is only a factor of two, not the 2000 that the white-noise formula suggests.
- **EMA on top of cosine-to-zero is mostly redundant at the end.** Decaying the step already shrinks the noise ball. EMA earns its place mid-run, by smoothing the validation curve so early stopping selects less on noise.
- **Schedule-Free is Polyak averaging from step zero.** Evaluating at the wrong sequence (forgetting the optimiser's eval switch) is its silent failure, and stacking an EMA on it averages twice.
- **Weight averaging is valid within one run only.** Across seeds, average predictions, which is what TabM does cheaply.
- **Under chronological training an EMA is a lag.** It trades tracking bias against variance, as in LMS tracking theory.

### SAM

- **Full-batch SAM adds no shrinkage on a quadratic.** $L + \rho\|\nabla L\|$ has the same minimiser as $L$, so in linear regression it only adds oscillation.
- **Minibatch SAM under noise is a Jacobian penalty.** With residuals that are mostly noise, $\mathbb{E}\|\nabla L_B\|^2 \approx (\sigma^2/B)\,\overline{\|\nabla_w f(x_i)\|^2}$. So SAM adds roughly $\rho\,(\sigma/\sqrt{B})$ times the RMS parameter-Jacobian norm. Its strength depends on batch size, and it is constant for a linear model.
- **The CIFAR label-noise result does not transfer.** There, SAM helps by favouring the clean majority of examples before the flipped ones are memorised (Baek et al. 2024). In this regime every label is about 99% noise, so there is no clean subset.
- **For feature noise, inject input noise instead.** Noise present in both train and test needs no remedy, because the attenuated coefficient is already the best predictor. Only a shift in noise level matters, and input-noise injection gives a controllable input-Jacobian penalty at half the cost.
- **My judgment:** the doubled step cost is better spent on twice the ensemble members or twice the batch. I know of no solid evidence that SAM helps on low-SNR tabular data.

### Claims that fail or reverse

- **"Small-batch noise regularises."** The critical batch size (gradient noise over squared signal) is far above any feasible batch, so larger batches are nearly free.
- **"Train longer, interpolate, then generalise."** At SNR around $10^{-2}$, interpolation costs the full noise variance. Early stopping after a few epochs is the regime.
- **"Adam beats SGD."** Early-stopped gradient descent is approximately ridge with $\lambda \approx 1/(\eta t)$ (Ali et al. 2019). Early-stopped Adam instead bounds each weight's travel by about $\eta t$, an $\ell_\infty$ constraint that fits weak directions as fast as strong ones.
- **"Weight decay is a regulariser."** With a scale-invariant loss or normalised layers it sets the effective step, at about $\sqrt{2\eta\lambda}$.
- **"Muon and Lion are faster."** They are faster at reducing training loss on LLM and vision budgets, which is not the bottleneck here. Orthogonalising a noise-dominated gradient gives every singular direction equal energy. I could not show this is fatal (a linear response to sub-threshold signal survives in expectation), so treat it as a lab, not a claim.
- **"Nondeterminism is a nuisance."** With discrete decisions and path dependence it becomes a parity failure between backtest and live.

**How the pieces interact.** Date batching sets the noise structure. Adam normalises it and bounds outliers. Averaging removes what is left, if the window is long enough. SAM's strength then depends on batch size, and every per-batch operation (BatchNorm, per-date loss normalisation, cross-sectional transforms) makes the trained function depend on batch composition, which is what the invariance module tests.

## 3. Practitioner patterns

### Rank-to-normal

$z_{i,t} = \Phi^{-1}\!\big(r_{i,t}/(N_t+1)\big)$, with $r_{i,t}$ the rank of $x_{i,t}$ within universe $U_t$. It is invariant to any increasing per-date transform, so it destroys per-date location, dispersion, skew and tails, and keeps only the cross-sectional copula.

**Failure:** $z$ is a feature of $(i, U_t)$, not of instrument $i$.

- If 20% new names enter above the old universe, the old median instrument moves to $\Phi^{-1}(0.4) = -0.25$ with no change in its raw value.
- The support depends on $N_t$: the top instrument gets 2.06 at $N=50$, 2.88 at $N=500$ and 3.40 at $N=3000$.
- On a day with three times normal dispersion, the input is unchanged, so prediction magnitude is wrong even when ranking is right.
- Live inference on a partial universe changes every input.

**Fix:** append per-date dispersion statistics, and fix the reference universe.

### Factor MLP

$\hat y_{i,t} = \beta_\theta(x_{i,t})^\top f_t$, identified only up to $\beta \to A^\top\beta$, $f \to A^{-1}f$. If $f_t$ is a constant $\lambda$, this is an ordinary MLP with a $K$-wide last layer. The factor structure constrains co-movement, not the mean.

**Failure:** fitting $\hat f_t$ from the same date's returns inside the batch. That measures explained co-movement (total $R^2$ in Kelly, Pruitt and Su 2019, and Gu, Kelly and Xiu 2021), and it puts no pressure on predictability. The model looks excellent and has predictive $R^2$ near zero.

### Multi-horizon MLP

Heads $\hat y^{(h)} = w_h^\top\phi_\theta(x)$ on targets $Y^{(h)} = \sum_{j \le h} r_{t+j}$. Under uncorrelated increments, $\mathrm{Cov}(e^{(h)}, e^{(h')}) = \sigma^2\min(h, h')$, whose inverse is tridiagonal. The efficient loss is therefore independent regressions on non-overlapping forward increments, each weighted by inverse variance; cumulative heads are sums of increment heads.

**Failure:** unweighted loss on overlapping cumulative targets. The trunk is trained on the longest horizon's noise, with the first increment's noise counted once per head. Consecutive samples share $h-1$ of $h$ increments, so effective sample size is $T/h$, and validation leaks without a purge gap of $h_{\max}$.

### Scorer nets

$s_{i,t} = g_\theta(x_{i,t})$ with loss $-\frac{1}{T}\sum_t \rho_t(s, y)$. The gradient is

$$\frac{\partial\rho}{\partial s_i} = \frac{1}{N\sigma_s}\Big(\frac{\tilde y_i}{\sigma_y} - \rho\,\frac{\tilde s_i}{\sigma_s}\Big),$$

which sums to zero and is orthogonal to $\tilde s$. At $\rho \approx 0$ it is the gradient of regression on per-date standardised targets, so the IC loss is not a different objective to first order.

**Failure:** scale and location are unidentified.

- Score magnitudes are arbitrary and can drift per date, so any threshold or sizing rule on raw scores is meaningless.
- Weight decay is no longer a regulariser. Norms shrink until the effective angular step settles near $\sqrt{2\eta\lambda}$.

### Gate nets

$\hat y = g_\phi(x)\odot f_\theta(x)$, with gate gradient proportional to $f\cdot(y - gf)\cdot g(1-g)$ and expert gradient proportional to $g$.

**Failure:** the gate is fitted on the residual of the model it gates, using the same labels, so it selects in-sample luck. A closed gate is also absorbing, because the expert behind it gets no gradient. A gate on date-level regime features is the worst case: its effective sample size is the number of regime episodes. In a mixture of experts at low SNR, expert losses are indistinguishable, so the router goes uniform and the model becomes an ensemble.

### Add-on nets

$\hat y = b(x) + a_\theta(x)$, trained on $r = y - b(x)$ with $b$ frozen. For a ridge base, $r$ keeps a fraction $\lambda/(d_j^2+\lambda)$ of $y$ along each singular direction, and $X^\top r = \lambda\beta_\lambda$.

**Failure:** the add-on undoes the base's regularisation. Its first gradient step points along the base's own coefficients, and an unregularised linear add-on on the same features returns exactly OLS. Training on in-sample residuals makes it worse, because the test-time residual contains the base's overfit error that the add-on never saw.

**Fix:** cross-fitted base predictions, and a learnable coefficient on $b$.

### GRU with session memory

A fast state reinitialised each session from a slow one: $h_{s,0} = \tanh(W m_{s-1} + U c_s)$, with $m_s = (1-z_s)m_{s-1} + z_s\tilde m_s$ updated once per session. A lag of five sessions is five Jacobian factors on the slow path, against thousands on the fast one.

**Failure:** the slow path is decorative, or the state distribution differs between training (short chunks from reset) and live (continuous carry).

**Tests:** zero $m$ at inference and see whether anything changes; check that step-by-step streaming matches batched evaluation.

### Transformer history path

$\hat y = f_{\text{snap}}(x_{i,t}) + f_{\text{hist}}(X_{i,t-L:t})$.

**Failure:** the history branch adds negative out-of-sample value and nobody runs the ablation.

- Engineered snapshot features are already functions of the history, so the incremental information is second-order.
- Once the snapshot branch has taken the easy signal, the history branch sees a residual with even lower SNR and fits noise.
- One early-stopping clock then serves two branches that overfit at different times (Wang, Tran and Feiszli 2020).

**Fixes:** train the history branch as an add-on with a zero-initialised fusion weight; give each branch its own head and loss; use branch dropout.

## 4. The sequence and linear-attention spine

**One equation.** Let the state be a matrix $S_t \in \mathbb{R}^{d_v\times d_k}$ with

$$S_t = \mathcal{T}_t(S_{t-1}) + v_t k_t^\top, \qquad o_t = S_t q_t,$$

where $\mathcal{T}_t$ is linear in $S$ and depends on the input only. Unrolled, $o_t = \sum_{s\le t} v_s\,w_{ts}$ with $w_{ts} = k_s^\top A_{s+1}\cdots A_t\, q_t$: attention with a path-dependent metric. Softmax attention is the far end of the space, with a state that grows with $T$.

| Model | State | Transition | Depends on | Write | Read |
|---|---|---|---|---|---|
| GRU | $h\in\mathbb{R}^d$ | $\mathrm{Diag}(1-z_t)$ | $x_t$ and $h_{t-1}$ | $z_t\odot\tilde h_t$ | $h_t$ |
| RG-LRU | $h\in\mathbb{R}^d$ | $\mathrm{Diag}(a_t)$, $a_t = a^{c r_t}$ | $x_t$ | $\sqrt{1-a_t^2}\odot i_t\odot x_t$ | $h_t$ |
| Mamba-1 | $S\in\mathbb{R}^{D\times N}$ | elementwise $\exp(\Delta_t^{(c)}A_n^{(c)})$ | $x_t$ | $(\Delta_t\odot x_t)B_t^\top$ | $S_tC_t$ |
| Mamba-2 | $S\in\mathbb{R}^{P\times N}$ per head | scalar $a_t$ | $x_t$ | $(\Delta_t x_t)B_t^\top$ | $S_tC_t$ |
| Linear attention | $S\in\mathbb{R}^{d_v\times d_k}$ | identity | none | $v_tk_t^\top$ | $S_tq_t$ |
| Gated DeltaNet | same | $S\,\alpha_t(I-\beta_tk_tk_t^\top)$ | $x_t$ | $\beta_tv_tk_t^\top$ | $S_tq_t$ |
| KDA | same | $S\,\mathrm{Diag}(\alpha_t)(I-\beta_tk_tk_t^\top)$ | $x_t$ | $\beta_tv_tk_t^\top$ | $S_tq_t$ |

The KDA row is my transposition of the paper's convention; check the orientation against the source (unverified).

**The three design axes:**

- **Whether the transition depends on the state.** The GRU's does, which blocks parallel composition. Everything after it keeps the update affine in $S$, so steps compose associatively: $(A_1,b_1)$ then $(A_2,b_2)$ gives $(A_1A_2,\ b_1A_2+b_2)$.
- **Transition structure.** Scalar, then diagonal, then identity-minus-rank-one, then diagonal-plus-low-rank. Diagonal steps compose in $O(d)$, so a scan works. Rank-one corrections need chunkwise accumulation: a product of $C$ such factors is $I - WK^\top$ with $C$ columns.
- **Write rule.** Additive (Hebbian), or error-correcting. The delta rule $S_t = S_{t-1} - \beta_t(S_{t-1}k_t - v_t)k_t^\top$ is one LMS step on $\tfrac12\|Sk_t - v_t\|^2$.

Today's convex-combination bound sits on the write axis: $(1-a)$ preserves level, $\sqrt{1-a^2}$ preserves variance for white input.

**Caveats on noisy continuous series:**

- **The inductive bias is a bank of EWMAs with input-dependent half-lives.** That is close to the engineered features the learner already has, so expect small increments. A fixed-gate real positive diagonal recurrence with $N$ states has an impulse response $\sum c_n a_n^k$ with at most $N-1$ sign changes: it can be band-pass like MACD but cannot oscillate.
- **Full overwrite is the wrong default under observation noise.** With $\beta = 1$ and unit keys, $S_tk_t = v_t$ exactly, so the memory stores the last noisy value with no averaging. The right prior is a Kalman gain, $\beta_t = 1/t$ for a constant, or the steady-state gain for a drifting level.
- **Noisy inputs drive the gates.** One bad print can close a gate and wipe the state for the whole memory horizon, so winsorising inputs matters more than for an MLP.
- **"Variance preserving" assumes white input.** For AR(1) input with coefficient $\phi$, the state variance is $(1+a\phi)/(1-a\phi)$: about 100 at $a = \phi = 0.99$.
- **$\Delta_t$ is not elapsed time.** It is learned from content. For irregular timestamps and overnight gaps, feed real elapsed time or multiply it in.
- **Keys never repeat exactly.** Retrieval becomes kernel regression with errors in variables, and L2-normalised keys discard move size.
- **Gates will stay near initialisation.** The gradient that would move them is weak, so initialise decay rates to the data's timescales.
- **Parallel training and step-by-step inference are different numerical paths.** The parity test is mandatory.
- **For lookbacks of a few hundred steps, quadratic attention is cheap.** KDA's 3:1 hybrid and its cost advantages are LLM-scale decisions. Its value here is conceptual, which is why it is last on the spine.

## 5. Labs and check questions

### Labs

Each is 30 to 80 lines, and the predictions are analytic.

1. **Adam's noise ball.** Linear regression on fresh pure-noise labels, with feature variances from 1 to $10^{-6}$. Naive: weights stay at zero and Adam is indifferent to feature scale. Predicted: weight variance flat in $\lambda_j$ under SGD, proportional to $\lambda_j^{-1/2}$ under Adam, capped at $\eta/(2\lambda_{wd})$ under AdamW. It should scale with $1/\sqrt{B}$ for Adam and $1/B$ for SGD.
2. **BatchNorm on date batches.** Target $y_{i,t} = m_t x_{i,t}$ with $m_t$ a date-level feature. Naive: BatchNorm is harmless. Predicted: with one date per batch the model cannot see $m_t$ in train mode and cannot learn the interaction, and evaluation behaves differently again. LayerNorm learns it.
3. **The add-on that un-shrinks.** Ridge base at high $d/n$ and low SNR, then an add-on on in-sample residuals versus cross-fitted ones. Predicted: the linear add-on recovers OLS and loses to the base alone out of sample.
4. **IC loss and weight decay.** Train a scorer with $-\mathrm{IC}$ under AdamW on fresh data, for several $(\eta, \lambda)$ pairs. Naive: weight decay regularises the ranking. Predicted: score dispersion drifts, and pairs with equal product $\eta\lambda$ reach the same steady-state noise.
5. **Parity harness.** Put a NaN at a future time step, or in one instrument, and see which outputs become NaN. Compare batch of one, batch of $B$, and streaming. Apply it to a TCN with "same" padding, a window-normalised model, and a session GRU. Then measure the flip rate at a threshold, with and without inventory feedback, in fp32 and bf16. The numeric part is hardware-dependent, so record it and do not assume it.
6. **Redundant history branch.** Snapshot features are EWMAs of the history that the sequence branch also sees. Compare joint training with staged training behind a zero-initialised fusion weight. Measure the history branch's incremental out-of-sample $R^2$. Predicted: negative under joint training.

### Check questions

1. **Add-on.** Show that an unregularised linear add-on on ridge residuals gives $\beta_{OLS}$, and that its first gradient is $\lambda\beta_\lambda$.
2. **Loss weights.** Refute "per-horizon loss weights prioritise the one-day head under Adam". Then show the GLS loss on cumulative targets equals independent regressions on increments.
3. **Variance preservation.** Construct an input for which RG-LRU's state variance is 100 times the input variance.
4. **Oscillation.** Prove that $\sum_{n=1}^N c_n a_n^k$ with $a_n \in (0,1)$ has at most $N-1$ sign changes. Construct MACD with $N = 2$, and state what an oscillating kernel would need.
5. **Flip rate.** Scores are standard normal with a threshold at $1\sigma$. Compute the flip rate at a relative perturbation of $10^{-6}$, and the perturbation needed for 2%. Name two amplifiers that close the gap.
6. **SAM.** Show that $L + \rho\|\nabla L\|$ has the same minimiser as a quadratic $L$. Derive the minibatch penalty $\rho(\sigma/\sqrt{B})\cdot\mathrm{RMS}\|\nabla_w f\|$ and explain why it vanishes as a regulariser for a linear model.

Two spares: the median-instrument shift and support change under rank-to-normal, and the EMA decay needed for a tenfold variance reduction when $\phi = 0.999$ (about 0.9999).
