# E1 and Limitations (draft)

Draft for Sreevatsan (due 8 Dec), edited and owned by Nishumbh; all numbers come from the benchmark runs of 23 Nov 2026.

## E1: Validating the simulator on real traces

**Question.** E1 asks whether our simulator behaves like published results on real traffic. We need its compute saving on real workloads to be in line with an independent, published simulator, and to know where and why the two disagree.

**Setup.** We use six real traces. Four come from the Qwen-Bailian release [bailian]: traceA (43,058 requests), traceB (172,800), thinking (10,812) and coder (43,011), each about two hours long. Two come from the Madsys release [madsys]: freeinference (327,548 requests over 7 days) and chutes (515,817 over 131 days). Blocks are 16 tokens. Our reference is PrefixSim [prefixsim], the simulator behind the trace study in [fancy]. We ran two benchmarks. The first, the PrefixSim grid, runs PrefixSim alone on the six full traces with 8 algorithms, 2 cost models and 9 cache sizes from 4k to 1M blocks; 600 of the 648 planned runs finished. The second, the slice comparison, replays the same requests through our simulator and through PrefixSim on 8 slices (traceA[:4000], traceA[:8000], traceB[:4000], thinking[:3000], coder[:3000], freeinference[:2000], chutes[:2000] and chutes[:5000]) at 0.5x, 1x, 2x, 4x and 8x each slice's peak pinned blocks, for 160 results in all. The peak pinned count is the largest number of blocks held by requests in flight at once, so 1x is the smallest capacity at which our simulator never overflows. Costs are uniform in the slice comparison, so compute saving equals block hit ratio. Bailian records have no end times, so we assign each request a duration of 1 ms plus 30 ms per output token; the Madsys traces carry real completion times. On our side the slice comparison ran test-only stand-in LRU and FIFO policies (`RefLRU` and `RefFIFO` from `tests/reference.py`), because the team's policies had not been merged when the numbers were produced.

**Agreement with PrefixSim.** For LRU the two simulators agree from 1x upwards: the difference in compute saving is within 0.025 on every slice, within 0.006 from 2x, and within 0.001 at 8x. Below 1x they diverge deliberately. At 0.5x the gap reaches -0.090 on thinking and -0.122 on coder, because our model keeps every block of a running request pinned and overflows when those blocks do not fit, whereas PrefixSim has no notion of requests overlapping in time. FIFO is slightly higher on our side, by 0.000 to 0.031 from 1x upwards. This is consistent with our cache always keeping a block's parent, while PrefixSim's FIFO can evict a parent and keep its children, but we have not tested that explanation.

![Our simulator against PrefixSim, per slice](../../experiments/figures/e1_compare_ours_vs_prefixsim.png)

*Difference in compute saving (ours minus PrefixSim) for LRU and FIFO on each slice, against capacity as a multiple of peak pinned blocks.*

**Which algorithm is best.** On the PrefixSim grid under uniform cost, LRU is the best online algorithm in 33 of the 50 (trace, cache size) cells and FIFO wins none. LFU wins 15 cells and is strongly workload-dependent: it is best on traceB at all 9 sizes, yet on freeinference and chutes it is the worst by a wide margin, 0.344 and 0.352 below PrefixSim's offline Belady reference [Belady 1966] (citation pending docs/references_check.md) on average. Table 1 gives the per-trace picture, including the headroom between LRU and that reference. We treat Belady as the ceiling in PrefixSim's model only. The headroom is large on traceA and coder, where LRU is 0.128 and 0.125 below it on average, and small on freeinference and chutes, where LRU is within 0.02 by 64k and 256k blocks respectively.

| trace | cells | LRU wins | LFU wins | LRU mean distance to Belady | largest LRU gap (size) |
|---|---|---|---|---|---|
| traceA | 9 | 5 | 2 | 0.128 | 0.245 (32k) |
| traceB | 9 | 0 | 9 | 0.068 | 0.158 (4k) |
| thinking | 9 | 7 | 2 | 0.050 | 0.115 (4k) |
| coder | 9 | 7 | 2 | 0.125 | 0.196 (4k) |
| freeinference | 7 | 7 | 0 | 0.023 | 0.081 (16k) |
| chutes | 7 | 7 | 0 | 0.032 | 0.080 (16k) |

*Table 1. PrefixSim grid, uniform cost: cells won per algorithm and LRU's distance from Belady.*

![Compute saving against cache size, six traces](../../experiments/figures/e1_compare_algorithms.png)

*PrefixSim's compute saving against cache size for each algorithm on the six full traces under uniform cost.*

**A cost-aware policy.** Under the position-weighted Qwen3-Coder cost model, where deeper blocks cost more to recompute, GDSF [Cherkasova 1998] (citation pending docs/references_check.md) beats LRU on average on five traces, by +0.006 to +0.029, and loses by 0.007 on chutes.

![Compute saving under the weighted cost](../../experiments/figures/e1_compare_costaware.png)

*Compute saving of random, LRU, GDSF and Belady under the position-weighted cost model.*

**Why the simulators differ.** Ten hand-built sequences replayed in both simulators isolate six modelling differences. D1: we serve a request at its start, PrefixSim at its completion, one request at a time with no time model. D2: we count only the leading run of cached blocks as hits, PrefixSim counts every cached block, even after a miss. D3: we evict only leaves, so the cache stays prefix-closed, whereas PrefixSim may evict any block. D4: we pin every block of every running request, PrefixSim only the arriving request's blocks while it is added. D5 concerns requests larger than the cache. Our simulator admits the blocks that fit and counts the overflowed blocks as misses; PrefixSim skips such a request entirely and leaves it out of every count, so the two hit ratios average over different sets of requests. In the slice comparison this happens only on chutes at 0.5x, where PrefixSim skipped 49 requests on chutes[:2000] and 100 on chutes[:5000]. D6: our recency stamp is the request's start, PrefixSim's is its completion, applied deepest block first. For sequential requests without memory pressure the two LRUs agree exactly, and every gap above traces back to these six differences.

**Reproduction.** After `make setup` (docs/setup.md), the E1 configuration runs with `python -m prefixadv.experiments experiments/configs/e1.yaml --run` and produces the main E1 figure below. The numbers quoted in this section come instead from the full-trace grid and slice benchmarks, produced by `scripts/e1_prefixsim.py` and `scripts/e1_slices.py` and plotted by `scripts/e1_compare_plots.py`.

[figure pending: regenerated at the 9 Dec freeze] ![Compute saving against cache size per policy, E1 configuration](../../experiments/figures/e1_saving.pdf)

*Compute saving against cache size per policy on the E1 configuration, next to PrefixSim's numbers.*

## Limitations

The slice comparison is provisional. Our side ran test-only stand-in LRU and FIFO policies, because the team's policies were not merged when the numbers were produced, so the comparison must be rerun with the real policies before its numbers are final. The algorithm ranking is a statement about PrefixSim's implementations, not ours: it tells us which algorithms do well on real traffic, not that our simulator reproduces each of them.

The slices are small, between 0.4% and 28% of each trace, and always the opening stretch, so they may not represent later traffic. The slice size is bounded by speed: our Python simulator manages only about 3,300 to 9,100 requests per minute depending on the trace, while PrefixSim is 8 to 45x faster on chutes and 70 to 300x on traceA. The grid is also incomplete. The 48 runs at 4,096 and 8,192 blocks on freeinference and chutes do not exist, because PrefixSim then loads the whole trace into memory and needs over 10 GB, so those panels start at 16k.

Bailian has no end times, and the request durations we assume have a large effect. traceA's peak in-flight blocks are 17,260 at 10 ms per output token, 33,649 at 30 ms and 83,168 at 100 ms. Every Bailian capacity in E1 is therefore tied to the 30 ms value, and a different value would move the 1x point and the regime below it.

The modelling differences D1 to D6 mean that the two simulators answer slightly different questions. Agreement from 1x upwards shows that they coincide where overlap and memory pressure play no role, not that either model is the right one for a serving engine. In the same spirit, Belady is the ceiling only within PrefixSim's model, where any block can be evicted and requests are served one at a time; we do not claim it bounds policies under our pinning and prefix-closure rules, and we defer the precise statement to docs/references_check.md.

Our trace readers do not key sessions: they drop Bailian's chat_id and Madsys's session_id, and a request's first block is a poor proxy, since one first block covers 51% of traceA's requests. Any session-level analysis needs those fields restored.

Finally, E1 measures average behaviour on real traffic and says nothing about worst cases. Those are the subject of E2 to E4.

### Sources for the numbers

- Draft date and run date: docs/e1_findings.md (header).
- Request counts: docs/concurrency.md (concurrency table and Madsys notes); days and block size: docs/e1_findings.md ("What was run", terms).
- Grid and slice benchmark sizes (8, 2, 9, 648, 600, 160, slice names, 0.5x to 8x): docs/e1_findings.md ("What was run"); experiments/results/e1_slices_meta.json; line counts of e1_prefixsim.jsonl (600) and e1_slices.jsonl (160).
- Duration model: docs/concurrency.md (Bailian duration model).
- Agreement, divergence and FIFO paragraph: docs/e1_findings.md (bottom line and section 4).
- Table 1, LFU, headroom and GDSF: docs/e1_findings.md (sections 1 to 3).
- D1 to D6: docs/e1_findings.md (section 4) and docs/prefixsim_parity.md.
- Skipped requests 49 and 100: `prefixsim_skipped` at the 0.5x capacities in experiments/results/e1_slices_meta.json.
- Limitations: docs/e1_findings.md (Limits, sections 5 and 6) and docs/concurrency.md (sensitivity table, throughput).
