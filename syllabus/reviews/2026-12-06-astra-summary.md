**Teach the session-memory GRU immediately after today’s gates lesson. Then teach the forecast-time information set, date-grouped losses, and live-replay parity before comparing architectures.** Moving all of Stage D forward would separate Mamba from its most useful comparisons. Pivoting straight to Stage A would waste the opportunity to use today’s GRU derivation to solve a real state-management problem.

I saved the [full five-question syllabus review](2026-12-06-astra-full-review.md). It includes the outcome for each proposed session, the source corrections, six PyTorch lab designs, and worked answers to six construction questions. The lab results below are analytical predictions. The labs were not run.

## 1. Sequence and module grouping

I recommend **27 further sessions of 45 minutes**, or **20 hours 15 minutes after today**. The brief says “24 topics” and lists 22 numbered groups. Several groups contain multiple mechanisms. I used the named subjects as the coverage requirement.

| Sessions | One 45-minute module per number |
|---|---|
| 1–5 | **1** Session GRU, reset, detach, and overnight carry. **2** Decision timestamp, eligible universe, label maturity, and walk-forward splits. **3** Rank-to-normal and the plain snapshot MLP. **4** Scorers, daily IC, and date-grouped batches. **5** Inference parity, numerical margins, and trade flips. |
| 6–9 | **6** Momentum, Adam, AdamW, clipping, and schedules on one gradient trace. **7** Which iterate to deploy, covering tail means, EMA, SWA, LAWA, and Schedule-Free. **8** SAM and ASAM on one exact minimax problem. **9** Muon and Lion on one nearly rank-one gradient matrix. |
| 10–15 | **10** Residual MLPs and numerical embeddings. **11** Conditional factor forecasts. **12** Multi-horizon heads and shared innovations. **13** Frozen baselines and additive corrections. **14** Feature gates, expert routing, and abstention. **15** TabM and correlated ensemble members. |
| 16–19 | **16** Convolution on structured surfaces and \(1\times1\) channel mixing. **17** Causal temporal convolution, dilation, and receptive fields. **18** Fixed linear memory, the S4 bridge, and RG-LRU. **19** Mamba-1 selectivity, discretization, and affine scan. |
| 20–25 | **20** Softmax attention, causal masks, and a pre-norm Transformer block. **21** FT-Transformer against TabM and residual MLPs. **22** Axial panel mixing. **23** Snapshot-plus-history fusion. **24** Linear attention and Mamba-2 SSD. **25** Gated DeltaNet and KDA. |
| 26–27 | **26** Tabular denoising, mask estimation, and supervised auxiliary reconstruction. **27** Temporal patch masking, historical availability, and downstream transfer. |

Four changes do most of the work.

- **Split Stage B.** The date sampler helps define the objective. Teaching it after SAM leaves the learner unable to say which objective SAM perturbs. Execution parity belongs early because every later model comparison relies on it.
- **Put causal convolution before the SSMs.** Starting with \(h_t=Ah_{t-1}+Bu_t\), the learner can derive the fixed impulse response \(CA^jB\). Mamba’s input dependence then answers a precise question: what becomes possible when two sequences no longer share that fixed kernel? [S4](https://arxiv.org/abs/2111.00396), [Mamba](https://arxiv.org/abs/2312.00752)
- **Split Mamba-1 from Mamba-2.** Mamba-1 belongs beside input-conditioned recurrence. SSD belongs beside attention, because its recurrence can be unrolled into a signed, causal weighted sum. That gives the learner two independent ways to verify the same output. [SSD, §2.4](https://arxiv.org/html/2405.21060v1#S2.SS4)
- **Split masked autoencoding by what the loss rewards.** VIME’s tabular corruption-mask prediction and imputation, a supervised AE-MLP’s auxiliary loss, and visible-patch image MAE are different objectives. Use PatchTST for a primary time-series example. In the temporal module, ask whether the entire encoder input was available when its output would have been used. Bidirectional processing of an already observed lookback can pass that test. [VIME](https://proceedings.neurips.cc/paper/2020/hash/7d97667a3e056acab9aaf653807b4a03-Abstract.html), [image MAE](https://arxiv.org/abs/2111.06377), [PatchTST](https://arxiv.org/abs/2211.14730)

I would keep today’s prepared lesson and qualify the counting claim. A GRU initialized in the unit box with a bounded candidate cannot store a literal unbounded count in one coordinate. An LSTM cell escapes the unit-box restriction, but if \(f_t\le a<1\) and writes have magnitude at most \(M\), then \(|c_t|\le a^t|c_0|+M(1-a^t)/(1-a)\). Independent gates enable near-addition over a chosen finite horizon. Exact indefinite counting needs a stronger assumption.

## 2. Optimization, batching, and backtest integrity

**The first optimizer decision is what gets one vote.** Let \(L_t\) be the mean pointwise loss on the \(n_t\) eligible instruments at decision time \(t\). Sampling rows uniformly targets \(\sum_t n_tL_t/\sum_t n_t\). Sampling dates uniformly and averaging within date targets \(\sum_t L_t/D\). If the two disagree, a change in batching can reverse a model comparison even in exact arithmetic.

Daily Pearson IC introduces a further distinction. The mean IC of fragments of one date generally differs from the IC of the full date. Gradient accumulation over separately normalized fragments preserves the wrong objective. Compute the full-date correlation, potentially by combining differentiable sufficient statistics across shards, before averaging over dates. For intraday decisions, “date” here means the contemporaneously observable decision cross-section.

**More instruments and more dates buy different kinds of precision.** Suppose one coordinate of the gradient is \(g_{ti}=u_t+e_{ti}\), with independent dates, independent idiosyncratic terms, and finite variances. For \(D\) dates with \(n\) instruments each,

\[
\operatorname{Var}(\bar g)=\frac{\sigma_u^2}{D}+\frac{\sigma_e^2}{Dn}.
\]

A thousand additional instruments on the same date leave the common-shock term intact. Serial dependence and overlapping labels introduce further covariance. Estimate gradient variation across dates or blocks at frozen weights. If sampling regimes with probabilities \(q_t\) for a target weighted by \(p_t\), use \(p_t/q_t\) or explicitly accept a different target. [Gradient noise scale](https://arxiv.org/abs/1812.06162)

**AdamW is the working baseline I would teach.** Its update is

\[
w_j^+=(1-\eta\lambda)w_j-\eta\frac{\hat m_j}{\sqrt{\hat v_j}+\epsilon}.
\]

The scheduled rate \(\eta\), the coordinate gain \(\eta/(\sqrt{\hat v_j}+\epsilon)\), and the actual displacement are different quantities. One extreme date can inflate \(\hat v_j\) and suppress later updates in that direction. With \(\beta_2=.999\), the contribution of a squared-gradient shock takes about **693 optimizer steps** to halve. Changing dates per step changes the amount of data those 693 steps represent. It also changes the cumulative shrinkage \(\prod_k(1-\eta_k\lambda)\) per pass. Coupled L2 regularization in Adam enters both gradient moments and behaves differently. Clipping a date before aggregation and clipping the whole update likewise give different influence to volatile dates. [AdamW](https://arxiv.org/abs/1711.05101)

**Muon and Lion earn a geometry lesson, not a presumption of superior out-of-sample return.** Muon pushes a hidden matrix’s momentum update toward its polar factor. Weak singular directions receive greater relative weight and can contain either overlooked signal or estimation noise. Lion takes the coordinatewise sign of a smoothed gradient. That bounds the magnitude of the signed step while an outlier can still influence future signs through momentum. Compare separately tuned parameter groups and learning rates. A directly relevant finance preprint found that SGD, Adam, and Muon could give similar held-out next-day stock volatility errors and appreciably different forecasts and turnover. Its full-history turnover diagnostic included fitting observations, and executable signal timing was unverified. It supports measuring decision differences without establishing a winner for risk-adjusted return. [Muon](https://kellerjordan.github.io/posts/muon/), [Lion](https://arxiv.org/abs/2302.06675), [Cortesi et al., Appendix G](https://arxiv.org/html/2603.02620#A7)

**SAM’s noisy-label argument has a clean limit.** For scalar half-squared population loss \(R(w)=C+A(w-w_*)^2/2\), the exact SAM envelope is

\[
\max_{|\delta|\le\rho}R(w+\delta)
=C+\frac A2\bigl(|w-w_*|+\rho\bigr)^2.
\]

Independent mean-zero label noise changes \(C\) and leaves the minimizer at \(w_*\). With classical measurement error in the feature, the quadratic is centered at the attenuated regression slope, and SAM leaves that attenuation in place. In a finite panel the batch matters because
\(\mathbb E_B\max_\delta L_B(w+\delta)\ge\max_\delta\mathbb E_BL_B(w+\delta)\).
A separate adversary for each date can penalize disagreement across dates. ASAM addresses sensitivity to parameter scaling. Neither method fixes stale features or a misaligned baseline. Budget approximately two gradient evaluations per SAM update and distinguish equal-exposure from equal-compute comparisons. [SAM](https://arxiv.org/abs/2010.01412), [ASAM](https://proceedings.mlr.press/v139/kwon21b.html)

**Averaging can reverse from beneficial to harmful when the optimum moves.** If \(w_k=\theta_0+vk+\epsilon_k\) with independent noise variance \(\sigma^2\), a steady-state EMA with decay \(q\) has bias \(-vq/(1-q)\) and noise variance \(\sigma^2(1-q)/(1+q)\). A uniform tail of \(K\) iterates lags by \(v(K-1)/2\). Correlated checkpoints give less variance reduction. The interpretation depends on the clock: the last hundred shuffled updates on one historical window do not correspond to the most recent hundred market observations. SWA, latest-checkpoint averaging, and an EMA also weight the training trajectory differently. Schedule-Free evaluates gradients at an interpolation and deploys an internally averaged point. Its reference implementation has an optimizer evaluation mode in addition to the model’s evaluation mode. Compare that intended point before adding a second average. [Polyak–Juditsky](https://doi.org/10.1137/0330046), [SWA](https://arxiv.org/abs/1803.05407), [LAWA](https://arxiv.org/abs/2209.14981), [Schedule-Free implementation](https://github.com/facebookresearch/schedule_free)

**The brief overgeneralizes the 2–3% trade-flip figure.** Optiver observed about **0.2% of inputs** changing trade decision between repeated batched runs. Batched versus singleton inference changed decisions on **2–3% of inputs in a smaller sample**. In the long backtest, flipped decisions totaled **2.5% of the number of trades in the batched run**. In its controlled experiment, moving the input’s batch position changed its output. Holding position fixed and changing size or companions gave identical values on that setup. Split-K and related reduction-order mechanisms explain how layout dependence can arise. They imply no universal flip rate. [Optiver’s measurements](https://www.optiver.com/in-exchange/batch-invariance-in-neural-network-backtests/), [Thinking Machines’ kernel analysis](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)

For a useful backtest comparison, freeze the **economic inputs** first: timestamp, universe, transformed features, model mode, recurrent state, and prior holdings. Vary execution packing and measure per-score differences, distance to the trade boundary, changed decisions, turnover, and net outcome. If \(|\Delta s|\le\delta\), a fixed threshold can flip only within \(\delta\) of the boundary. A top-\(k\) set is stable if its boundary gap exceeds \(2\delta\). Then run a separate test that changes the eligible universe. A cross-sectional rank or allocation can legitimately move in that experiment.

## 3. The eight practitioner patterns

1. **Rank-to-normal MLP.** With midrank \(r_{it}\) among \(n_t\) eligible names, use \(z_{it}=\Phi^{-1}(r_{it}/(n_t+1))\). The silent loss is absolute scale. Cross-sections \((-1,0,1)\) and \((-10,0,10)\) give identical inputs, even when only the latter clears costs. No downstream architecture can recover the distinction from those ranks alone. Compare raw inputs, ranks, and ranks plus point-in-time dispersion. Specify ties, missingness, and eligibility.

2. **Factor MLP.** If \(y_{i,t+h}=\beta_\theta(x_{it})^\top f_{t+h}+\epsilon_{i,t+h}\) with conditional mean-zero residual, the forecast is \(\beta_\theta(x_{it})^\top E_t[f_{t+h}]\). The main failure is using the realized forward factor extracted from the same returns being predicted. Also specify which matrix is low-rank: \(M_t=B_t\Lambda_t\) across names and horizons has rank at most \(k\). One scalar output per name with freely varying exposures gives little testable restriction by itself. [Conditional autoencoder asset pricing](https://doi.org/10.1016/j.jeconom.2020.07.009)

3. **Multi-horizon MLP.** Use \(\hat y_{it,h}=a_h^\top z_\theta(x_{it})+b_h\), with horizon-specific weights and maturity masks. For cumulative independent increments of common variance, \(\operatorname{Cov}(Y_h,Y_k)=\sigma^2\min(h,k)\). An apparent win at four horizons can reflect one correctly predicted innovation. Evaluate paired differences by horizon and block them by forecast origin. Impose increment additivity only when the scaling and normalization conventions preserve it.

4. **Scorer net.** A shared \(s_{it}=f_\theta(x_{it})\) trained on mean daily Pearson IC has no incentive to distinguish \(s_{it}\) from \(a_ts_{it}+b_t\) for \(a_t>0\). Its main failure is using an uncalibrated score as expected edge against a fixed trading cost. Spearman loses all strictly increasing scale information. Hard ranks also have zero derivative almost everywhere. Use an explicit ranking surrogate or portfolio objective and evaluate the sizing and turnover rule that will actually trade. [Cross-sectional learning to rank](https://arxiv.org/abs/2012.07149)

5. **Gate nets.** A feature gate \(v(x)\odot\sigma(u(x))\), a mixture \(\mu=\sum_j\pi_j f_j\), and a trade/pass decision require different objectives. For softmax routing, \(\partial\mu/\partial f_j=\pi_j\) and \(\partial\mu/\partial u_j=\pi_j(f_j-\mu)\). An early routing imbalance can starve the rare-regime expert of both data and gradient. A trade gate minimizing \(\sum g\ell\) for nonnegative losses can instead win by always passing. Inspect held-out regime coverage and specify the value of abstention.

6. **Add-on net.** Freeze \(b\), train \(u_\psi\) on historical forecast residuals, and deploy \(b+\nu u_\psi\). The silent failure is mistaking reversal of baseline shrinkage for new signal. Ridge gives \(X^\top(y-X\hat w)=\lambda\hat w\). A second learner using the original columns can undo that penalty. Use forward out-of-time baseline predictions when the base was fitted, then compare the complete pipeline with both the original and a retuned baseline.

7. **GRU with session memory.** For instrument \(i\), session \(d\), and event \(k\), use \(h_{i,d,k}=\mathrm{GRU}(x_{i,d,k},h_{i,d,k-1})\), with opening state zero or \(T(s_{i,d-1},\Delta\tau)\). The silent failure is keying state by batch slot or loading it from a later chunk. Detachment preserves the forward value while cutting credit assignment. Reset removes the value. Swap the order of two instruments at the open and require keyed replay to match event-by-event inference.

8. **Transformer history path.** For snapshot \(X\) and history \(H\), the population gain available under squared loss is exactly
   \[
   E\!\left[\big(E[Y\mid X,H]-E[Y\mid X]\big)^2\right].
   \]
   This gives the branch a well-defined job. If both branches contain statistic \(c\), an additive fusion can move \(g(c)\) from one branch to the other without changing a single prediction. Branch magnitude and attention weights cannot establish incremental information. Compare snapshot-only, history-only, joint, and a parameter-matched snapshot model. Then intervene on historical order while preserving current features and a plausible input distribution. A frozen snapshot plus history correction helps distinguish branch starvation from lack of useful history.

## 4. A unified sequence-model spine

Use one head’s memory \(S_t\in\mathbb R^{n\times p}\), with key dimension \(n\), value dimension \(p\), and read \(S_t^\top q_t\). Ask two questions throughout: **Can the transition be computed before seeing the old state? What does a write do to an association already in memory?**

- **GRU.** \(h_t=z_t\odot h_{t-1}+(1-z_t)\odot\tilde h_t\). The gates and candidate generally depend on \(h_{t-1}\). The diagonal carry in this expression is only one part of the full Jacobian. A conventional GRU therefore lacks an input-precomputed affine scan.
- **RG-LRU.** With input-derived gates \(r_t,i_t\), \(\alpha_t=a^{8r_t}\) elementwise, and
  \[
  h_t=\alpha_t\odot h_{t-1}+\sqrt{1-\alpha_t^2}\odot i_t\odot x_t.
  \]
  Small \(r_t\) preserves the old state. The square-root factor preserves variance in the scalar fixed-gate example when old state and gated innovation have equal variance and zero covariance. Correlated financial inputs can violate that calculation. The diagonal core costs \(O(Td)\) and stores \(O(d)\) streaming state. [Griffin, §2.4](https://arxiv.org/html/2402.19427v1#S2.SS4)
- **Mamba-1.** Each inner channel has \(n\) state coordinates. The base rates \(A\) are learned, while \(\Delta_t,B_t,C_t\) are input-selective. Retention uses \(e^{\Delta_t A}\). Exact zero-order hold with frozen coefficients gives \(\bar B_t=\Delta_t\phi_1(\Delta_t A)B_t\), where \(\phi_1(z)=(e^z-1)/z\) and \(\phi_1(0)=1\). The authors’ reference scan uses \(\Delta_tB_tu_t\) for the injection. Teaching both prevents the learner from deriving one recurrence and unknowingly testing another. Core work is \(O(Tdn)\) for \(d\) channels. [Mamba paper](https://arxiv.org/abs/2312.00752), [versioned reference implementation](https://github.com/state-spaces/mamba/blob/v1.2.0/mamba_ssm/ops/selective_scan_interface.py)
- **Mamba-2 SSD.** Absorb input step factors into the write. Then \(S_t=a_t S_{t-1}+b_tv_t^\top\), with a **scalar retention per head** shared across its matrix state. Starting from zero gives
  \[
  S_t^\top c_t=\sum_{j\le t}(c_t^\top b_j)\left(\prod_{\ell=j+1}^{t}a_\ell\right)v_j.
  \]
  This is the attention connection. The weights can be signed and do not have to sum to one. The core takes \(O(Tnp)\) serial work with \(O(np)\) streaming state per head. The chunked algorithm exploits structure to put most work into matrix multiplications. [SSD](https://arxiv.org/html/2405.21060v1#S2.SS4)
- **Gated DeltaNet and KDA.** First decay the memory, \(H_t=D_tS_{t-1}\). Then correct its current prediction at the write key:
  \[
  S_t=H_t+\beta_tk_t(v_t-H_t^\top k_t)^\top
      =(I-\beta_tk_tk_t^\top)D_tS_{t-1}+\beta_tk_tv_t^\top.
  \]
  Gated DeltaNet uses \(D_t=\alpha_tI\). KDA uses channel-specific diagonal \(D_t\), giving a diagonal-minus-rank-one transition. **Decay comes first.** Reversing the factors generally changes the answer. For unit \(k_t\) and ideal \(\beta_t=1\), the new read at that key equals \(v_t\). A subsequent write at a correlated key can disturb it. The token update costs \(O(np)\). The 3:1 ratio in Kimi Linear describes three KDA layers per full MLA layer in its hybrid language model. Those full layers retain history-dependent cache size and quadratic dense prefill work. [Gated DeltaNet](https://arxiv.org/abs/2412.06464), [KDA, Eq. 1 and §4](https://arxiv.org/html/2510.26692v1)

The common scan law is \((A_2,U_2)\circ(A_1,U_1)=(A_2A_1,A_2U_1+U_2)\). Associativity gives a way to parallelize. **Transition structure determines the cost.** Diagonal products stay diagonal. Products of KDA transitions generally accumulate rank in their correction terms, so a naïve dense prefix product throws away the advantage. Specialized chunk algorithms use compact products, triangular operations, and boundary states. Fixed head and chunk sizes give linear scaling in \(T\). Speed on the learner’s actual lookbacks remains an empirical question. [Griffin’s scan comparison](https://arxiv.org/html/2402.19427v1#S4.SS2), [KDA’s chunk algorithm](https://arxiv.org/html/2510.26692v1#S3)

For financial data, supply **elapsed time**, instrument identity, session boundaries, and missing-event semantics. A learned \(\Delta_t\) cannot infer a weekend from two identical feature vectors unless the stream conveys the gap. Repeated correlated keys can cause successive noisy observations to overwrite the same association. Compare event-time decay, explicit \(e^{-\lambda\Delta\tau}\), fixed linear memory, and selective updates at matched state capacity. Even Mamba’s own audio ablation favored LTI layers close to the raw waveform in its tested setup. [Mamba, Appendix E.4.1](https://arxiv.org/html/2312.00752v2#A5.SS4.SSS1)

## 5. Six labs and six check questions

Each proposed lab has an outcome the learner can predict before seeing the plot.

| PyTorch lab | Decisive observation |
|---|---|
| **1. The unlearnable spread** | Alternate \((-1,0,1)\) and \((-10,0,10)\) equally often, with \(y=x\). The optimal rank-only output is \((-5.5,0,5.5)\). Its MSE is **13.5**, yet its daily IC is **1**. A raw linear input attains zero MSE. |
| **2. Reverse the conclusion by pooling dates** | On date A use scores \((0,1)\), labels \((1,0)\). On B use \((10,11)\), labels \((11,10)\). Both daily ICs are **−1**. Pooled IC is **\(99/101\)**. Differentiate the two-name daily IC and discover it has zero gradient almost everywhere. |
| **3. Perturb before or after averaging** | For \(L_j(w)=(w-j)^2/2,\ j=\pm1,\ \rho=.25\), the maximum of the mean at \(w=0\) is **0.53125**. The mean of the per-date maxima is **0.78125**. A scalar grid suffices to expose what date-local SAM optimizes. |
| **4. Produce a trade flip, then isolate its cause** | Compare peers under BatchNorm training and fixed-statistics evaluation. Separately, explicit float32 parenthesization of \(10^8-10^8+1\) gives **1 or 0**, crossing a threshold of 0.5. Finally measure a real frozen layer under different packing. Zero observed flips on that device is a valid result. |
| **5. Overwrite a keyed memory** | Write 1 and 3 at the same unit key. Additive memory reads **4**. A full delta write reads **3**. Then use an oblique key and unequal channel decays to make the correctly and incorrectly ordered KDA transitions disagree. Compare serial and chunked evaluation in float64. |
| **6. Improve reconstruction while destroying the signal** | Generate independent \(A,S\) with variances 100 and 1, input \((A,A,S,S)\), and target \(S+\epsilon\). Expose one copy of each feature and reconstruct the other through a rank-one linear bottleneck. Population reconstruction keeps \(A\). Its frozen code has zero predictive covariance with \(S\). A supervised rank-one code can retain \(S\). |

For retrieval and transfer, I would use these six questions. The answer keys fit on a tutor page.

1. **Can adding an instrument legitimately move another instrument’s forecast?** Construct both cases. Adding an eligible peer can change a normalized rank or panel-attention input. Merely moving a frozen transformed row between execution slots preserves its mathematical per-row MLP output.
2. **Can a ridge residual be linearly predictable from the original features?** Yes. \(X^\top r=\lambda\hat w\). A correction can recover shrinkage deliberately removed by the first fit. Later-date incremental performance is what distinguishes useful correction from overfitting.
3. **How independent are horizons 1 and 5?** For independent equal-variance innovations, same-origin cumulative outcomes have correlation \(1/\sqrt5\). Adjacent five-period outcomes have correlation \(4/5\). Carrying the result over to forecast errors requires an assumption about the forecasts.
4. **Can a large history branch contribute zero unique information?** Yes. Give both branches a shared statistic \(c\) and transfer any \(g(c)\) between additive outputs. All predictions stay fixed. Branch magnitude cannot answer the information question.
5. **Do the gates guarantee indefinite counting or variance preservation?** A fixed forget gate \(f<1\) with unit writes gives \(c_t=(1-f^t)/(1-f)\). For RG-LRU, choosing the innovation equal to the old unit-variance state gives variance \((a+\sqrt{1-a^2})^2>1\) for \(0<a<1\). Each guarantee needs its own assumptions.
6. **When can a new key disturb a previous read without changing the trade?** For \(D=I,\beta=1\), writing at unit key \(\ell\) changes the read at \(k\) by \((k^\top\ell)(v-S^\top\ell)\). Project this through the score head and compare its magnitude with the original decision margin. That connects the recurrence to an observable trading consequence.

The most revealing early exercise is **Lab 1**. A learner can build the optimal predictor allowed by the inputs, achieve perfect daily IC, and still miss every distinction needed for a cost-sensitive trade. Once that result is established, the later questions about factor forecasts, history branches, optimizer comparisons, and backtest parity have a concrete purpose.
