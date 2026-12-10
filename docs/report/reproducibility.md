# Reproducibility

Where each number in the report comes from. Result files are in `experiments/results/`, configs
in `experiments/configs/` and figures in `experiments/figures/`. A config runs with
`python -m prefixadv.experiments <config> --run`; without `--run` only its figures are redrawn.

## E1: validating the simulator on real traces

- Request counts: docs/concurrency.md (concurrency table and Madsys notes); days and block size: docs/e1_findings.md ("What was run", terms).
- Grid and slice benchmark sizes (8, 2, 9, 648, 600, 160, slice names, 0.5x to 8x): docs/e1_findings.md ("What was run"); experiments/results/e1_slices_meta.json; line counts of e1_prefixsim.jsonl (600) and e1_slices.jsonl (160).
- Duration model: docs/concurrency.md (Bailian duration model).
- Agreement, divergence and FIFO paragraph: docs/e1_findings.md (bottom line and section 4).
- Table 1, LFU, headroom and GDSF: docs/e1_findings.md (sections 1 to 3).
- D1 to D6: docs/e1_findings.md (section 4) and docs/prefixsim_parity.md.
- Skipped requests 49 and 100: `prefixsim_skipped` at the 0.5x capacities in experiments/results/e1_slices_meta.json.
- E1 limitations (last chapter): docs/e1_findings.md (Limits, sections 5 and 6) and docs/concurrency.md (sensitivity table, throughput).
- GDSF against LRU under uniform cost (30 of 50) and the `random_compute` rule: experiments/results/e1_prefixsim.jsonl; external/PrefixSim, RandomCompute.c.

## Delayed reuse on real traces (version 2)

- Runs: `experiments/configs/e1_delayed.yaml` and `e1_mooncake_delayed.yaml`, with results in
  `e1_delayed.jsonl` and `e1_mooncake_delayed.jsonl`. The version 1 column agrees with the LRU
  rows of `e6.jsonl`.
- Source notes: `docs/e1_findings.md` ("Version 2: delayed reuse"). The PrefixSim comparison
  under delayed reuse is in `docs/prefixsim_parity.md`.

## Theorem 3 and the cycle family

- Check 1, Theorem 3's OPT formula against the exact solvers (4,860 cases):
  `python scripts/check_theorem3.py` (about 15 s). It also checks the DP, counts the cases where
  OPT with holes is lower, and checks that FIFO, LFU, cost_aware and `hardened` miss every request.
- Check 2, the LRU and OPT closed forms against the simulator and the exact solvers (180 cases),
  then Table D and its figure: `python scripts/lower_bound.py` (about 13 s).
- Tests: `tests/test_lower_bound.py`.

## E2, E3 and E7

- The E2, E3 and E7 result files are committed in `experiments/results/` (`e2.jsonl`, `e3.jsonl`, `e7.jsonl`). Tables B, C and E and the counts in the E7 bullets were rechecked against them on 10 Dec 2026, and every value matches.
- Table B′: `python -m prefixadv.experiments experiments/configs/e2_full.yaml --run`, run 11 Dec 2026 at commit ed0ab63 (24,192 rows in `experiments/results/e2_full.jsonl`). The cells were run in parallel on rented CPU containers with the same Python and locked package versions, then written in cell order as the runner writes them; 40 sampled cells rerun locally gave identical rows, and the 5,616 cells shared with `e2.jsonl` match it apart from the commit stamp and timings (and a `holes: false` field the runner now writes).
- Table A: `python scripts/baseline_table.py` at commit 1c71ea5; seed 0.
- Table E and the version 2 counts: `python -m prefixadv.experiments experiments/configs/e2.yaml --run` then `e7.yaml`, run 10 Dec 2026 at commit cd78033 (5,616 rows: the 3,744 version 1 cells again and 1,872 version 2 cells). The version 1 rows reproduce the 9 Dec run exactly: Table B and every sequence in `experiments/handoff/e2_top50.jsonl` are identical.
- Table C and the E3 results: `python -m prefixadv.experiments experiments/configs/e3.yaml --run`, run 10 Dec 2026 at commit 298672d (1,936 rows, about 30 minutes on 15 cores).
- Table B and the E7 counts: `python -m prefixadv.experiments experiments/configs/{e2,e3,e7}.yaml --run`, run 9 Dec 2026. Results are in `experiments/results/`, one row per cell. E2 was interrupted by a reboot and resumed: 463 rows carry commit 1c71ea5 and 3,281 carry 0a36488, which differ only in the resume step of the runner, not in the search or the scoring.
- The two-session check: an exhaustive enumeration over every sequence of length 4–6 (about 20 s); the forced-eviction argument in E2 makes it a confirmation rather than the evidence.
- Lower-bound family, Table D and its figure: `python scripts/lower_bound.py` (about 13 s), which first checks the closed forms against the exact solvers.
- Timings used for the grid choice: local search on this machine (20 logical cores), measured 8–9 Dec.

## E4 to E6

- Results: `experiments/results/e4.jsonl` (900 rows), `e5.jsonl` (240 rows), `e5_tpt10.jsonl`
  (160 rows), `e5_attacker.jsonl` (420 rows), `e5_attacker_bailian.jsonl` (878 rows), `e5_attacker_hardened.jsonl` (649 rows),
  `e5_p2_policies.jsonl` (240 rows), `e6.jsonl` (144 rows), `e6_grid.jsonl` (864
  rows), `e6_grid_delayed.jsonl` (432 rows, commit 9e6eb92). The E6 files were first written from trees with uncommitted changes; a rerun from a clean
  checkout of `06c0259` gave the same rows apart from the commit stamp and timings, and replaced
  them. `e5_attacker.jsonl`, `e5_attacker_bailian.jsonl` and `e5_attacker_hardened.jsonl` are concatenations of one run per
  slice, in config order, kept in `experiments/results/parts/`. Slices are independent and the
  rows carry no stamp, so this is the file a single run writes; a rerun of traceA on the current
  code reproduced its 146 rows exactly.
- Code: `analysis/patterns.py`, `adversary/amplify.py`, `analysis/trace_match.py`,
  `analysis/p2_policies.py`, `analysis/attacker.py`, `policies/hardened.py`,
  `analysis/hardened_eval.py` under `src/prefixadv/`.
- Run each of `experiments/configs/{e4,e5,e5_tpt10,e5_p2_policies,e5_attacker,e5_attacker_bailian,e5_attacker_hardened,e6,e6_grid,e6_grid_delayed}.yaml` with
  `python -m prefixadv.experiments <config> --run`; without `--run` only the figures are redrawn.
  The E4 input, `experiments/handoff/e2_top50.jsonl`, is written by `scripts/e2_top_sequences.py`
  from `e2.jsonl`, and the annotated examples by `scripts/e4_examples.py`.
- The positive controls, the round-robin check and the LFU sequence under "What it fixes" were
  computed with the code above, outside the experiment runners; they have no result file.
- Figures in `experiments/figures/`: `e4_features.pdf`, `e4_amplification.pdf`, `e5_patterns.pdf`,
  `e5_tpt10_patterns.pdf`, `e5_p2_policies.pdf`, `e5_attacker_requests.pdf`, `e5_attacker_pinned.pdf`,
  `e5_attacker_bailian_requests.pdf`, `e5_attacker_bailian_pinned.pdf`,
  `e5_attacker_hardened_requests.pdf`, `e5_attacker_hardened_pinned.pdf`, `e6_grid_delayed_length.pdf`, `e6_worst.pdf`, `e6_trace.pdf`, `e6_grid_length.pdf`, `e6_grid_capacity.pdf`.
  `e5_patterns.pdf` shows one setting only: K = 0.5x, P1 window 40, P2 window 20 and count 4.

## Stretch B

`experiments/results/holes.jsonl` (8,736 rows, commit 6ac5d66; config
`experiments/configs/holes.yaml`), figures `experiments/figures/holes_ratio.pdf` and
`holes_length.pdf`. The cells were run in parallel on rented CPU containers with the same Python
3.13.14 and locked package versions. Cells are deterministic given their seeds: 48 sampled cells
rerun locally (40 with holes, 8 without, every policy) gave identical rows. The E2 reproduction is
the check above. Tests: `tests/test_stretch_b.py`.
