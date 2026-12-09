# Pre-Registration: Semantic Visualization of the 36 Rules of the 4-Sensor ANFIS

Status: Phases 0–3 done, Phase 4 next. 2026-12-09 · `main` @ `abf7a8e`. Scope narrowed on 2026-12-09: one ANFIS seed per task (seed 1000). Review, interrogation and decisions: [plan-review.md](plan-review.md). Open item: approval of the 160-episode rollout set (§3).

## 1. Scope & Objective

**Contribution:** Read the trained 4-sensor Cartesian ANFIS (36 rules, `walker / clean`, `stand, walk, run, flip`) as `IF…THEN` rules, and show per task which rules the latent $z$ depends on and whether they make sense. Post-hoc analysis of existing T6.5 checkpoints and of model-generated rollouts. No training, no return comparison, no ablation.

**Gap:**

- The existing 1D marginal plots of the ANFIS look nearly identical across clean tasks:
  - T6.2 `ref_binned_slices.png` averages the raw output $\hat r_\phi(s)$ in 25 equal-width bins of one sensor; T6.3 `figures/z_reward/*.png` does the same for the implied reward $B(s)^\top\Sigma_B^{-1}z$. Both are **M plots**: each bin also mixes in the effect of the other sensors, which move together.
  - Both come from T6.2 runs under shifted dynamics with 800k-step `final` checkpoints, not from the clean T6.5 `best` checkpoints.
  - Neither shows what a rule says, and neither shows which rules fire while the robot moves.
- It is unknown whether the tasks really look alike or the plots hide the differences.
- Learned Gaussian terms carry no guaranteed meaning: in the 40 T6.5 Walker checkpoints (`<task>_best.pt`, 10 seeds × 4 tasks), terms with adjacent-center gap below half a σ occur in several seeds (smallest gap/σ 0.03), the stored term index is not in center order in many seeds (e.g. `walk` `horizontal_velocity`: ascending in 4/10), and σ is often 1–3 standardized units. Labels must come from physical centers and widths, not from the words low/mid/high.

**Hard constraints:**

1. Every number comes from **model-generated rollouts**. No RND dataset sampling and no automatic fallback (`collect_reference_set`, `FBReplayBuffer`, `dataset_path` are forbidden in new code; a test enforces it). A failed precondition stops the run.
2. Primary deliverable: a per-task `IF…THEN` table.
3. **One ANFIS seed per task: seed 1000** for `stand, walk, run, flip`. The goal is to read one model's rules, not to measure how stable they are across training runs. Seed 1000 was named in the plan from the start and is a rollout seed for `z_ft`; it is not chosen by how readable its table looks. Consequence: a finding about one seed does not show it holds for the others, and the report must say so.
4. Core definitions unchanged: $z=\text{weighted\_z}(\hat r_\phi,B)$ (mean of $\hat r_\phi(s_i)B(s_i)$, rescaled to length $\sqrt{d_z}$), ALE, ICE, H-statistic. No warm-start model, no $\Delta r_\phi$, no visible-fraction metric.

## 2. Primary Comparison

Old: 1D M plots of raw $\hat r_\phi$ from shifted-dynamics runs. New: the rules themselves, conditional views of $\hat r_\phi$, and rules in action, all on clean T6.5 `best` checkpoints and clean rollouts.

| Group | Arm | What it shows | Held Fixed | What Changes |
|---|---|---|---|---|
| **Primary** | `IF…THEN` table | 36 rules per (task, latent), seed 1000: term center ± σ in physical units, THEN coefficients in physical units, importance $c_k$, support | checkpoint, latent, state set | task, latent |
| **Primary** | Reward-space views | ALE + ICE of $\hat r_\phi$ per sensor (true reward as reference curve), H-statistic for the 6 sensor pairs, 2-D plots for the two largest-H pairs | same | view, replacing 1D M plots |
| **Primary** | Rule-activation timeline | top-3 firing rules vs $\hat r_\phi$ and true reward over an episode | same | adds the dynamic view |

**Latents.** Only two are rolled out: `z_r` (the task's original latent, `meta["z_r"]`) and `z_ft` (finetuned, `meta["z"]`). One table per (task, latent); the two are never pooled.

**State sets.** $\mathcal S(\tau,\ell)$: task $\tau$'s rollouts under latent $\ell$, used for that task's table, timelines and figures. $\mathcal S_{\text{pool}}(\ell)$: all four tasks' rollouts under $\ell$, built in Phase 2 but not needed now that cross-task and cross-seed numbers are dropped. $B(s)$ is computed from the frozen FB checkpoint on logged observations.

**Importance (in plain words).** $z$ is the sum of the 36 rules' contributions. Take rule $k$'s contribution out, leave the other 35 untouched (no re-weighting, no retraining), and compute $z_{-k}$. $c_k$ is the angle between $z$ and $z_{-k}$ on $\mathcal S(\tau,\ell)$: small means $z$ barely needs the rule, large means $z$ depends on it. Formally $c_k=\angle(z_{\text{full}},z_{-k})$, $z_{-k}$ from $\sum_{j\ne k}u_j$, $u_k=\frac1N\sum_i\bar w_kf_kB_i$. It does not say how much a retrained 35-rule model would lose, and two similar rules each look less important because the other covers for it. It is a number computed from stored values; no policy is run with $z_{-k}$.

**Table content.**
- IF: per sensor, term center ± σ in physical units (`x_std`·standardized + `x_mean`). Terms are numbered by center rank within each sensor. Rule strength is $\text{softmax}(\sum_i\log\mu_i/T)$ with $T=\sqrt D=2$, so every IF is soft and relative to the other rules.
- Quality flags: adjacent-center gap / mean σ (flag below 0.5; the cutoff is a working choice, not derived from data), and "always true" when σ exceeds the sensor range on the state set.
- THEN: $f_k(x)=\sum_j(W_{kj}/\sigma_j)x_j+(b_k-\sum_jW_{kj}\mu_j/\sigma_j)$.
- Rows sorted by importance; the top-m with their share of $\sum c_k$ first, the rest in an appendix.
- Rules are identified by their center-rank tuple, not by the stored index (this keeps a table the same if the term order in a checkpoint changes).

## 3. Frozen Protocol

| Factor | Value |
|---|---|
| Host & GPU | `idlab1` GPU0 for rollouts only; everything else CPU |
| Domain, Tasks | `walker / clean`; `stand, walk, run, flip`; sensors `torso_height, torso_upright, horizontal_velocity, angmomentum`; terms 3, 2, 3, 2 |
| Checkpoints | T6.5 `cmaes_anfis` (10 seeds `1000..1090`, `sep-CMA-ES`; **only seed 1000 is analyzed**): `artifacts/T6.5-more-env/dicos-zsrl-t65/runs/cmaes_anfis_walker_clean_ft<seed>/out/<same>/models/<task>_best.pt` (40 present) |
| FB model | `T4.1.3.1-residual-soft-q/zero-shot-rl-297/660000.pt`, sha256 `9b194f35…c31a8` |
| Rollout set (needs approval) | `z_r`: 4 tasks × 10 episodes; `z_ft` of seeds `1000, 1030, 1060`: 4 tasks × 3 seeds × 10 episodes; 160 episodes, env seeds `25..34` (selection used `5..24`); inference only; time measured on the smoke episode first |
| Timestep convention | The policy acts on $o_t$ with action $a_t$. After `env.step`, log $o_{t+1}$, the 4 sensors of $s_{t+1}$, $\bar w_k(s_{t+1})$, $\hat r_\phi(s_{t+1})$, true reward of $s_{t+1}$, $a_t$. $B$ is applied to $o_{t+1}$ and the ANFIS to the sensors of $s_{t+1}$, the pairing used in training |
| Stored | `artifacts/anfis-semantic-viz/rollouts/*.npz` with a manifest (checkpoint sha256, executed latent and its hash, seeds) |
| Compute Budget | Zero training; 160 inference episodes; the rest on CPU |
| Stage A → Stage B Gate | Stage B (`quadruped`, `point_mass_maze`, 4-sensor 36 rules from T6.5) only if you judge the Walker result clear |

**Implementation phases** (each ends in a checkable state; commit per phase; `./scripts/verify.sh` before each commit).

| Phase | Deliverable | Proof |
|---|---|---|
| 0 Preflight | artifact root, checkpoint resolver, FB loader with sha check, RND-free guard | all 40 checkpoints load via `load_anfis` (rule_indices (36,4), consequent (36,1,4)); FB sha matches; the guard test fails when `collect_reference_set`, `FBReplayBuffer` or `dataset_path` is planted |
| 1 Rollout logger | `RolloutRecord`, logger, smoke episode, then the 160 after approval | the manifest latent equals `meta["z_r"]` / `meta["z"]` exactly; $\sum_k\bar w_k=1$; logged $\hat r_\phi$ equals `model(sensors)` to 1e-5; one step checked by hand against `extract_sensors` with $B$ fed the same step's observation; 16 files holding 160 episodes, no NaN. No comparison with `evaluate_zs` returns (they change with batch size) |
| 2 State sets, $B$ | $\mathcal S(\tau,\ell)$, $\mathcal S_{\text{pool}}(\ell)$, $B$ cache, $z_{\mathcal S}$ | $\text{weighted\_z}(\sum_ku_k)=\text{weighted\_z}(\text{model}(x),B)$ to 1e-5 (algebra only); a test that fails on a planted observation/sensor misalignment; angle between $z_{\mathcal S}$ and the executed latent printed for 40 × 2 |
| 3 Table | tables per (task, latent) for seed 1000 (8 tables; the other 72 built earlier are not used), importance, support, checks | max $|\sum_k\bar w_kf_k^{\text{table}}-\hat r_\phi|<10^{-5}$ on all; unit conversion verified by hand on one rule; permuting term order in one checkpoint leaves the table unchanged; `stand` `z_ft` seed 1000 read by you |
| 4 Reward-space views | ALE, ICE, H-stat, 2-D | synthetic: ALE of $x_1+x_2^2$ recovers both parts; H of $x_1x_2$ large and of $x_1+x_2$ near 0; mean ICE equals partial dependence; `stand` seed 1000 figures for your eye |
| 5 Timelines | rule-activation timelines | strengths equal $\bar w_k$ recomputed from logged sensors; one figure per (task, latent) |
| 6 Report | `report.md`, figures, index/log rows | `./scripts/docs.sh build` passes; `./scripts/verify.sh` green; one script regenerates every number identically |

## 4. Decision Criteria

All numbers are descriptive. There is no significance test and no pre-registered separation cutoff; you judge by eye.

- **Table is readable and reasonable (per task and latent):** the table reproduces the model (max error below $10^{-5}$); the top-m rules cover most of $\sum c_k$; and the sign of the table's average slope of $\hat r_\phi$ on the sensors the true reward depends on agrees with the reward code. The sensors and expected directions are written down from the reward code in Phase 3, before any figure is seen. Disagreements are reported per sensor, not hidden.
- **Terms are usable:** per sensor, the term-quality flags are reported. A rule built on a flagged term is marked in the table instead of being read as a clean "low" or "high".
- **Tasks look different:** you compare the four tasks' seed-1000 tables and figures by eye: do the top rules, term positions and THEN slopes differ between tasks in ways that match what each task rewards? No cutoff and no cross-seed number. A finding for one seed is not shown to hold for the other nine.
- This plan does not test whether the rules cause performance. That was done in earlier experiments and is out of scope.
- Stage B runs only if you judge the Walker result clear.

**Needs your approval:** the rollout set (160 episodes: `z_r` 4 × 10; `z_ft` seeds `1000, 1030, 1060` 4 × 3 × 10; env seeds `25..34`).

**Not doing:** training or finetuning, return comparison, ablation or switch-back, significance tests, warm-start rebuilds, $\Delta r_\phi$, visible fraction, new tasks in Stage A, any RND sampling.
