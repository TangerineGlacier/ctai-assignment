# Experiment map: the paper's experiments and the code

The report (`Adversarial-Prefix-Cache-Eviction-Report.docx`, with its PDF, in this folder) groups the work into six experiments by the question each one
answers. The plan and the code still use E1 to E7 and stretch goal B. This file maps one to the
other. Configs are in `experiments/configs/`, results in `experiments/results/`, figures in
`experiments/figures/`. A config runs with `python -m prefixadv.experiments <config> --run`.

| Paper | Question | Plan | Configs and scripts | Result files | Figures |
|---|---|---|---|---|---|
| Experiment 1: Validating the simulator | Does our simulator agree with an independent one on real traffic, and does the request-duration model matter? | E1, its delayed-reuse rerun, the second duration model | `e1.yaml`, `e1_tpt10.yaml`, `e1_delayed.yaml`, `e1_mooncake.yaml`, `e1_mooncake_delayed.yaml`; `scripts/e1_prefixsim.py`, `scripts/e1_slices.py`, `scripts/e1_compare_plots.py` | `e1*.jsonl`, `e1_prefixsim.jsonl`, `e1_slices.jsonl`, `e1_slices_meta.json` | `e1_compare_ours_vs_prefixsim.png`, `e1_compare_algorithms.png`, `e1_compare_costaware.png`, `e1_saving.pdf`, `e1_delayed_saving.pdf` |
| Experiment 2: Choosing a search method | Which search finds bad sequences best, and is it close to the true worst case? | E3, plus the plan §6.4 baseline | `e3.yaml`; `scripts/baseline_table.py` | `e3.jsonl` | `e3_evaluations_lru.pdf`, `e3_evaluations_lfu.pdf` |
| Experiment 3: How bad can each policy get? | Worst cost ratio per policy, how it grows with length and cache size, a proved worst-case family, and what the worst sequences look like | E2 (core and full grid), the LRU lower-bound family, E4 | `e2.yaml`, `e2_full.yaml`, `e4.yaml`; `scripts/lower_bound.py`, `scripts/check_theorem3.py`, `scripts/e2_top_sequences.py`, `scripts/e4_examples.py` | `e2.jsonl`, `e2_full.jsonl`, `e4.jsonl`, `experiments/handoff/e2_top50.jsonl` | `e2_full_length.pdf`, `e2_length.pdf`, `e2_capacity.pdf`, `lower_bound_cycle.pdf`, `e4_features.pdf`, `e4_amplification.pdf` |
| Experiment 4: How serving details change the worst case | Do overlapping requests, delayed reuse or freer eviction make policies easier to exploit? | E7 (overlap, delayed reuse), stretch goal B (holes) | `e7.yaml` (with `e2.yaml`), `holes.yaml` | `e7.jsonl`, `holes.jsonl` | `e7_overlap.pdf`, `e7_reuse.pdf`, `holes_ratio.pdf`, `holes_length.pdf` |
| Experiment 5: Bad patterns and attackers in real traffic | Do the bad patterns occur in real traces, and how much can one extra user hurt the others? | E5 (patterns, LFU on the matches, attacker) | `e5.yaml`, `e5_tpt10.yaml`, `e5_p2_policies.yaml`, `e5_attacker.yaml`, `e5_attacker_bailian.yaml` | `e5.jsonl`, `e5_tpt10.jsonl`, `e5_p2_policies.jsonl`, `e5_attacker.jsonl`, `e5_attacker_bailian.jsonl` | `e5_patterns.pdf`, `e5_p2_policies.pdf`, `e5_attacker_requests.pdf`, `e5_attacker_pinned.pdf` |
| Experiment 6: Hardening LFU | Can a small change remove LFU's worst cases at no average cost, and does the fix hold under delayed reuse and an attacker? | E6, plus hardened under delayed reuse and against the attacker | `e6.yaml`, `e6_grid.yaml`, `e6_grid_delayed.yaml`, `e5_attacker_hardened.yaml` | `e6.jsonl`, `e6_grid.jsonl`, `e6_grid_delayed.jsonl`, `e5_attacker_hardened.jsonl` | `e6_grid_length.pdf`, `e6_trace.pdf`, `e6_worst.pdf`, `e6_grid_delayed_length.pdf` |

## Why this grouping

- **Experiment 1** stands alone: it checks the tool before anything is built on it.
- **Experiment 2 comes before Experiment 3**, because every worst-case number depends on the
  search, so the search has to be chosen and its accuracy known first.
- **Experiment 3** puts E2, the proved lower-bound family and E4 together: how bad each policy
  gets, the case where we can prove it, and what the bad sequences have in common.
- **Experiment 4** puts E7 and stretch goal B together: each changes one rule of the cache
  (requests overlap, blocks become reusable only when finished, any block may be evicted) and
  asks how the worst case moves.
- **Experiment 5** is E5: the step from synthetic worst cases to real traffic.
- **Experiment 6** is E6 with its later checks under delayed reuse and against the attacker.

## Theory

The theorems are not experiments. The paper states them in Background (Section 2.3) and gives the
proofs in Appendix A. Their numerical checks are `scripts/check_theorem3.py` (Theorem 3's
optimum, 4,860 cases), `scripts/lower_bound.py` (both closed forms, 180 cases) and
`tests/test_opt.py`, `tests/test_delayed.py`, `tests/test_lower_bound.py`.
