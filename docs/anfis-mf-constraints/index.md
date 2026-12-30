# ANFIS membership constraints and multi-domain rule grids

**Question:** Can the membership functions of the ANFIS that weights states for a frozen FB model be constrained so that its IF-THEN rules stay readable, without losing return?

**Answer:** Yes. Bounded ordered centers with spacing-coupled widths stop terms from crossing and nearly remove dead rules. Walker return is level with the unconstrained model at 10 seeds. Full account: [report.md](report.md).

**Adopted for the paper:** `constrained_bounded` with a uniform 3 terms per sensor on the exact reward sensors ([details](report.md#adopted-configuration-for-the-paper)).

## Progression

| Stage | What was run | Runs | Outcome |
|---|---|---|---|
| Stage 2 | 7 MF arms on clean Walker, grid 3,2,3,2, 3 seeds | 21 | Bounded ordered centers chosen |
| Seed extension (D3) | 7 more seeds for the bounded arm and the unconstrained baseline | 14 | Return gap shrinks to +8.7 points, 95% interval -6.3 to +22.8 |
| Stage 3 | 2 and 3 terms per reward sensor on Walker, Quadruped and Point Mass Maze, 10 seeds | 60 | Small grids suffice on Walker and Quadruped, Maze gains with 3 terms |
| Consequent order | Walker 3,3,3,3 with `zero_order` consequent, 10 seeds | 10 | Final IQM 574.2 vs 588.5, dead rules rise to 53.5% |

## Figures

- [Stage 2 arms: return and rule health](figures/fig1_stage2_ablation_pareto.png)
- [Walker MFs before and after constraints](figures/fig2_walker_mf_before_after.png)
- [Walker MFs over 10 seeds](figures/fig3_walker_mf_10seed_consistency.png)
- [Three-term MFs in all three domains](figures/fig4_multidomain_mf_t3.png)
- [Returns and rule health of each grid](figures/fig5_stage3_rule_grid_summary.png)
- [Point Mass Maze rule regions and weight field](figures/fig6_maze_2d_rule_map.png)

The configs are in `configs/anfis-mf-constraints/` and the analysis code is in `zero_shot_rl/analysis/anfis_mf_constraints/`.
