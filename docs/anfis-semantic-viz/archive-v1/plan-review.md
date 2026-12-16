# Review of the pre-registered plan (viz-plan.md @ abf7a8e)

Status: review only. No code changed. Read: `zero_shot_rl/finetune/anfis_z.py` (`collect_reference_set`, `warmstart_anfis`, `_build_latent_param`, `train_task`), `zero_shot_rl/finetune/anfis_updaters.py` (`ANFISLatent`, `evaluate_zs_with_steps`), `zero_shot_rl/latent/anfis.py` (`ANFIS.forward`, `firing_weights`, `weighted_z`), one real checkpoint (`stand_best.pt`, seed 1000), the resolved T6.5 config. Not run: any rollout, any B(s) computation. Claims below marked *read* come from code or the checkpoint; *inferred* means reasoned, not run.

## Keep (user constraints, not negotiable)

1. Core experiments use model-generated rollout data only. No sampling from the raw RND dataset, no automatic fallback to it.
2. Produce an `IF…THEN` table that explains a single task.
3. The goal is to see interpretability in the ANFIS.

## A. Gaps between the plan and the code

| # | Plan says | Code / data says | Kind |
|---|---|---|---|
| G1 | §2.2, §2.4, §3: z-space numbers "always use the 10,000 offline reference states" | Those states come from `collect_reference_set`, which reads the RND `dataset.npz` (*read*). Breaks Keep 1. | Structural |
| G2 | §5: rebuild the warm-start model with `init_from_data` + `warmstart_anfis` on the reference states | Both need the RND reference features (*read*). Breaks Keep 1. The checkpoint holds only `state_dict` and `meta` (`z`, `z_r`, `w_r`, warm-start mse/cos). It stores no features, no `B`, no warm-start weights (*read*). | Structural |
| G3 | §5 fallback: "use the true task reward as the reference" | An automatic fallback. Keep 1 forbids those. | Structural (rule) |
| G4 | §2.3 and §6: distance = 1 − Pearson of reward values "over the reference states", tasks vs seeds | With rollouts, each task visits different states, so there is no common state set unless one is built. | Structural |
| G5 | §6 success = "the new views separate the tasks" | Keep 3 asks for interpretability of the ANFIS. Tasks can be alike and each table still readable. | Structural |
| G6 | §4: `artifacts/.../runs/cmaes_anfis_walker_clean_ft<seed>/` | Real path: `.../runs/<run>/out/<run>/models/<task>_best.pt`. All 40 exist (*read*). `artifacts/` is gitignored, so the new worktree has none of it. | Local |
| G7 | §2.2: "consequent coefficients $W_kx+b_k$" | `ANFIS.forward` applies the consequent to the standardized input `(x−x_mean)/x_std` (*read*). The table must convert: physical slope $W/\sigma$, intercept $b-\sum W\mu/\sigma$. | Local |
| G8 | §2.2: "rule strengths $\bar w_k$" | They are a softmax of the product of Gaussians divided by temperature $\sqrt D=2$ (config `temperature: null`, `t_norm: product`) (*read*). A rule's "IF" is therefore soft and relative to the other 35 rules. | Local |
| G9 | §3: log sensors and $\bar w_k$ per step | `evaluate_zs_with_steps` logs neither; it returns only returns and step counts (*read*). A new logger is needed. | Local |
| G10 | §3: env seeds `25..34` | Checkpoint selection used eval seeds `5..24` (`eval_seed_start: 5`, `eval_episodes: 20`) (*read*). The plan's seeds are disjoint. Keep. | OK |
| G11 | §3: "about a minute" | The 2.6k steps/s came from batched training evals. Single-episode logging with B(s) is slower. Estimate only. | Local |
| G12 | §5: warm-start seed `ft_seed + 100×task_index` | Code: `seed = algo_cfg.seed + task_index*100`, then `torch.manual_seed(seed)`, and `evaluate_zs` runs before the ANFIS is built (*read*). Moot if G2 is resolved by dropping the rebuild. | Local |
| G13 | FB model for $B(s)$ | Local copy exists and its sha256 matches the config (`T4.1.3.1-residual-soft-q/zero-shot-rl-297/660000.pt`) (*read*). | OK |

## B. Risk grading

### Structural (they change what the conclusion means)

**S1. The RND dependence is three-fold (G1, G2, G3).** Everything defined "over reference states" must move to rollout states. The definitions of $z$, $c_k$, the visible fraction and ALE/ICE stay as written. Only the state set changes. Consequence: $z_{\mathcal S}$ computed on rollout states is *not* the $z$ the policy executed (that one used RND states; stored as `meta["z"]`). *Inferred.* The angle between the two must be reported for every checkpoint, or $c_k$ describes a latent nobody ran.

**S2. Warm-start quantities cannot be rebuilt RND-free (G2).** Two definitions depend on the warm-start model: $\Delta r_\phi=\hat r_\phi-\hat r_{\text{init}}$ and $\tilde u_k$ in $c_k$. Smallest edits, **both need your confirmation (D1)**:
- $\Delta r_\phi:=\hat r_\phi-r_{\text{true}}$, with $r_{\text{true}}$ logged on the rollouts. The warm-start fit had mse $2\times10^{-4}$ on RND states, so the two baselines should be close (*inferred*, not checked on rollout states).
- $c_k:=\angle(z_{\text{full}},z_{-k})$ with $\tilde u_k:=0$ (plain leave-one-rule-out). Equivalent to the plan's formula minus the $+\tilde u_k$ term.

Alternative if you prefer to keep warm-start semantics: refit a reference ANFIS on rollout states with `init_from_data` + `warmstart_anfis`. I advise against it: memberships would be re-initialized from different data, so "change from start" would mix in membership change and rule indices may not align.

**S3. Cross-task comparison needs a common state set (G4).** Proposal: build $\mathcal S_{\text{pool}}$ = all rollouts of all four tasks, equal weight per (task, latent, seed, episode). Use it for every cross-task and cross-seed number. Use $\mathcal S_{\text{own}}$ (a task's own rollouts) for that task's support, timelines and table. This also replaces H1: the RND-vs-visited contrast cannot be run. **D2:** reframe H1 as "own-task vs pooled coverage".

**S4. The success criterion does not match the goal (G5).** Proposal: the primary deliverable is the per-task `IF…THEN` table plus four checks that it is faithful and readable (Phase 3). Cross-task separation becomes secondary and stays by-eye (as you decided earlier).

### Local (one sentence each closes them)

| Gap | Assumption to add |
|---|---|
| G6 | All paths resolve from `ARTIFACT_ROOT` (default: main checkout `artifacts/`); Phase 0 asserts the 40 files load. |
| G7 | Table coefficients are in physical units, converted as above and checked against `model(x)`. |
| G8 | State the softmax and $T=\sqrt D$ in the table header; list term center and σ in physical units; flag any term with σ larger than the sensor's range on $\mathcal S_{\text{pool}}$ as "always true". |
| G9 | Add one rollout logger; sensors are read after `env.step`, same timestep as the observation fed to the policy and the logged reward. |
| G11 | Report measured steps/s from the smoke episode before launching the 160. |
| G3 | Remove the §5 fallback. If a precondition fails, stop and report. |
| selection | `best` is the max of 20-episode IQM over evals (selection bias). Say so once in the report. |

## C. Decisions for you

- **D1** the two minimal definition edits in S2 (Δ vs $r_{\text{true}}$; leave-one-rule-out $c_k$).
- **D2** H1 reframed as own-task vs pooled coverage; pooled set built as in S3.
- **D3** The primary deliverable is the per-task table (S4).
- **D4** The 160-episode rollout set (unchanged from before). Launch only after Phase 1 passes on one episode.

Until D1–D3 are answered, `viz-plan.md` marks every affected line `[PENDING D#]`.

## D. Interrogation (2026-12-09, Sonnet and Haiku reviewers; every finding re-run)

| # | Finding (evidence) | Outcome |
|---|---|---|
| I1 | $\Delta r=\hat r-r_{\text{true}}$ is dominated by scale and offset (stand `z_r`: $\hat r$ std 1.44 vs $r_{\text{true}}$ 0.39); visible fraction ≈ 0.99 for every vector, so it carries no information | **Decision: remove $\Delta r_\phi$ and the visible fraction** |
| I2 | z-space numbers depend on which latent was rolled out (angle($z_{\mathcal S}$, $z_{\text{true}}$) 95° under `z_r`, 3.5° under finetuned; Σc_k 29 vs 15) | **Decision: use exactly two latents, `z_r` and `z_ft`, one table each, never pooled** |
| I3 | Returns from `evaluate_zs` change with batch size (batch of 3 vs single: 662.7 vs 348.1 for seed 25) | **Decision: drop that check. Phase 1 checks which latent ran and that the logged ANFIS values are right.** |
| I4 | `z_r`, `meta["z"]`, `x_mean/x_std` were fit on RND states in training | **Decision: not relevant to this task; no new D-item** |
| I5 | Plan said sensors after `env.step` match the policy's observation. Probe: sensors before and after the step differ, policy sees $o_t$ | **Decision: fix.** One convention in §3: post-step $o_{t+1}$ with post-step sensors |
| I6 | `low/mid/high` is not guaranteed by training; two sensors have only 2 terms; term index order is not center order in many seeds (walk `horizontal_velocity`: 4/10 seeds ascending); some seeds have near-overlapping terms (gap/σ down to 0.03) | **Fix: physical center ± σ, center-rank numbering per seed, quality flags** |

Decisions D2 and D3 of §C are adopted in revised form (two latents; table first). D4: the 160-episode set is still awaiting your approval before Phase 1 launches it. Decided: no warm-start model is used; importance is leave-one-rule-out ($\tilde u_k:=0$).
