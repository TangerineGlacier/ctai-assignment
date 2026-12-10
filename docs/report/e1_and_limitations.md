# E1: validating the simulator on real traces

The PrefixSim numbers come from the benchmark runs of 23 Nov 2026.

**Question.** E1 asks whether our simulator behaves like published results on real traffic. We need its compute saving on real workloads to be in line with an independent, published simulator, and to know where and why the two disagree.

**Setup.** We use six real traces. Four come from the Qwen-Bailian release [bailian]: traceA (43,058 requests), traceB (172,800), thinking (10,812) and coder (43,011), each about two hours long. Two come from the Madsys release [madsys]: freeinference (327,548 requests over 7 days) and chutes (515,817 over 131 days). Blocks are 16 tokens. Our reference is PrefixSim [prefixsim], the simulator behind the trace study in [fancy]. We ran two benchmarks. The first, the PrefixSim grid, runs PrefixSim alone on the six full traces with 8 algorithms, 2 cost models and 9 cache sizes from 4k to 1M blocks; 600 of the 648 planned runs finished. The second, the slice comparison, replays the same requests through our simulator and through PrefixSim on 8 slices (traceA[:4000], traceA[:8000], traceB[:4000], thinking[:3000], coder[:3000], freeinference[:2000], chutes[:2000] and chutes[:5000]) at 0.5x, 1x, 2x, 4x and 8x each slice's peak pinned blocks, for 160 results in all. The peak pinned count is the largest number of blocks held by requests in flight at once, so 1x is the smallest capacity at which our simulator never overflows. Costs are uniform in the slice comparison, so compute saving equals block hit ratio. Bailian records have no end times, so we assign each request a duration of 1 ms plus 30 ms per output token; the Madsys traces carry real completion times. On our side the slice comparison runs the team's `lru` and `fifo` policies. A rerun on 10 Dec 2026 gave the same 160 values as the earlier run with test-only stand-ins.

**Agreement with PrefixSim.** For LRU the two simulators agree from 1x upwards: the difference in compute saving is within 0.025 on every slice, within 0.006 from 2x, and within 0.001 at 8x. Below 1x they diverge deliberately. At 0.5x the gap reaches -0.090 on thinking and -0.122 on coder, because our model keeps every block of a running request pinned and overflows when those blocks do not fit, whereas PrefixSim has no notion of requests overlapping in time. FIFO is slightly higher on our side, by 0.000 to 0.031 from 1x upwards. This is consistent with our cache always keeping a block's parent, while PrefixSim's FIFO can evict a parent and keep its children, but we have not tested that explanation.

![Our simulator against PrefixSim, per slice](../../experiments/figures/e1_compare_ours_vs_prefixsim.png)

*Difference in compute saving (ours minus PrefixSim) for LRU and FIFO on each slice, against capacity as a multiple of peak pinned blocks.*

**Which algorithm is best.** On the PrefixSim grid under uniform cost, comparing LRU, FIFO, LFU and random, LRU is the best in 33 of the 50 (trace, cache size) cells and FIFO wins none. LFU wins 15 cells and is strongly workload-dependent: it is best on traceB at all 9 sizes, yet on freeinference and chutes it is the worst by a wide margin, 0.344 and 0.352 below PrefixSim's offline Belady reference [Belady 1966; Mattson 1970] on average. Table 1 gives the per-trace picture, including the headroom between LRU and that reference. We treat Belady as the ceiling in PrefixSim's model only. The comparison leaves out PrefixSim's cost-aware algorithms, which were also run under uniform cost: its GDSF saves more than LRU in 30 of the 50 cells. The headroom is large on traceA and coder, where LRU is 0.128 and 0.125 below it on average, and small on freeinference and chutes, where LRU is within 0.02 by 64k and 256k blocks respectively.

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

**A cost-aware policy.** Under the position-weighted Qwen3-Coder cost model, where deeper blocks cost more to recompute, GDSF [Cherkasova 1998] beats LRU on average on five traces, by +0.006 to +0.029, and loses by 0.007 on chutes.

![Compute saving under the weighted cost](../../experiments/figures/e1_compare_costaware.png)

*Compute saving under the position-weighted cost model. The curve labelled "sampled cost/recency" is PrefixSim's `random_compute`, which samples 128 blocks and evicts the one with the lowest cost over recency; it is not a random policy. "Belady" here is `belady_compute`, a sampled heuristic, not a proven optimum.*

**Why the simulators differ.** Ten hand-built sequences replayed in both simulators isolate six modelling differences. D1: we serve a request at its start, PrefixSim at its completion, one request at a time with no time model. D2: we count only the leading run of cached blocks as hits, PrefixSim counts every cached block, even after a miss. D3: we evict only leaves, so the cache stays prefix-closed, whereas PrefixSim may evict any block. D4: we pin every block of every running request, PrefixSim only the arriving request's blocks while it is added. D5 concerns requests larger than the cache. Our simulator admits the blocks that fit and counts the overflowed blocks as misses; PrefixSim skips such a request entirely and leaves it out of every count, so the two hit ratios average over different sets of requests. In the slice comparison this happens only on chutes at 0.5x, where PrefixSim skipped 49 requests on chutes[:2000] and 100 on chutes[:5000]. D6: our recency stamp is the request's start, PrefixSim's is its completion, applied deepest block first. For sequential requests without memory pressure the two LRUs agree exactly, and every gap above traces back to these six differences.

**A second duration model.** The plan's risk table asks for E1 under two duration models, because Bailian's end times are estimated. We reran the four Bailian slices of our simulator's E1 run (the six policies at 0.5x to 8x) with 10 ms per output token instead of 30 ms (`experiments/configs/e1_tpt10.yaml`). Shorter requests overlap less, so each slice's peak pinned count, and with it every capacity, falls to 45% to 55% of its 30 ms value (traceA: 13,334 to 7,276 blocks at 1x). LRU's compute saving at each multiple:

| slice | 0.5x | 1x | 2x | 4x | 8x |
|---|---|---|---|---|---|
| traceA, 30 ms | 0.171 | 0.199 | 0.271 | 0.379 | 0.439 |
| traceA, 10 ms | 0.163 | 0.179 | 0.210 | 0.285 | 0.392 |
| traceB, 30 ms | 0.351 | 0.414 | 0.474 | 0.510 | 0.526 |
| traceB, 10 ms | 0.335 | 0.374 | 0.427 | 0.472 | 0.505 |
| thinking, 30 ms | 0.301 | 0.446 | 0.471 | 0.481 | 0.484 |
| thinking, 10 ms | 0.193 | 0.355 | 0.432 | 0.465 | 0.479 |
| coder, 30 ms | 0.214 | 0.373 | 0.449 | 0.503 | 0.531 |
| coder, 10 ms | 0.138 | 0.320 | 0.390 | 0.444 | 0.500 |

Savings at a given multiple are lower at 10 ms because the cache is smaller in blocks. At similar absolute sizes they are close (traceA: 0.199 at 13,334 blocks under 30 ms, 0.210 at 14,552 under 10 ms). The comparison between policies holds: FIFO stays within 0.003 of LRU, LFU is best on traceB at every multiple (at 8x under 30 ms all six policies are within 0.003 of each other), and on traceA LFU's lead over LRU at small caches ends between 13k and 29k blocks under both models. So the duration model moves the 1x point, as expected, but not the shape of the curves or the ranking. A rerun of the 30 ms slices on the current code reproduced all 120 values in `e1.jsonl`.

**Reproduction.** After `make setup` (docs/setup.md), the E1 configuration runs with `python -m prefixadv.experiments experiments/configs/e1.yaml --run` and produces the figure below. The numbers quoted above come instead from the full-trace grid and slice benchmarks, produced by `scripts/e1_prefixsim.py` and `scripts/e1_slices.py` and plotted by `scripts/e1_compare_plots.py`.

![Compute saving against cache size per policy, E1 configuration](../../experiments/figures/e1_saving.pdf)

*Compute saving against cache size for our six policies on the E1 configuration (run of 8 Dec on a machine without the PrefixSim binary, so no PrefixSim curves).*

## Sources for the E1 numbers

- Draft date and run date: docs/e1_findings.md (header).
- Request counts: docs/concurrency.md (concurrency table and Madsys notes); days and block size: docs/e1_findings.md ("What was run", terms).
- Grid and slice benchmark sizes (8, 2, 9, 648, 600, 160, slice names, 0.5x to 8x): docs/e1_findings.md ("What was run"); experiments/results/e1_slices_meta.json; line counts of e1_prefixsim.jsonl (600) and e1_slices.jsonl (160).
- Duration model: docs/concurrency.md (Bailian duration model).
- Agreement, divergence and FIFO paragraph: docs/e1_findings.md (bottom line and section 4).
- Table 1, LFU, headroom and GDSF: docs/e1_findings.md (sections 1 to 3).
- D1 to D6: docs/e1_findings.md (section 4) and docs/prefixsim_parity.md.
- Skipped requests 49 and 100: `prefixsim_skipped` at the 0.5x capacities in experiments/results/e1_slices_meta.json.
- E1 limitations (last chapter): docs/e1_findings.md (Limits, sections 5 and 6) and docs/concurrency.md (sensitivity table, throughput).
- GDSF against LRU under uniform cost (30 of 50) and the `random_compute` rule: experiments/results/e1_prefixsim.jsonl; external/PrefixSim, RandomCompute.c.

## Limitations

**E1.** The algorithm ranking is a statement about PrefixSim's implementations, not ours: it tells us which algorithms do well on real traffic, not that our simulator reproduces each of them.

The slices are small, between 0.4% and 28% of each trace, and always the opening stretch, so they may not represent later traffic. The slice size is bounded by speed: in those runs our Python simulator managed only about 3,300 to 9,100 requests per minute depending on the trace, while PrefixSim was 8 to 45x faster on chutes and 70 to 300x on traceA. The grid is also incomplete. The 48 runs at 4,096 and 8,192 blocks on freeinference and chutes do not exist, because PrefixSim then loads the whole trace into memory and needs over 10 GB, so those panels start at 16k.

Bailian has no end times, and the request durations we assume have a large effect. traceA's peak in-flight blocks are 17,260 at 10 ms per output token, 33,649 at 30 ms and 83,168 at 100 ms. E1's main run ties every Bailian capacity to the 30 ms value. A rerun at 10 ms (above) moves the 1x point to about half the blocks but leaves the shape of the curves and the policy ranking unchanged; we did not try values above 30 ms.

The modelling differences D1 to D6 mean that the two simulators answer slightly different questions. Agreement from 1x upwards shows that they coincide where overlap and memory pressure play no role, not that either model is the right one for a serving engine. In the same spirit, Belady is the ceiling only within PrefixSim's model, where any block can be evicted and requests are served one at a time; we do not claim it bounds policies under our pinning and prefix-closure rules, and `docs/references_check.md` (note 9) gives the precise statement.

The simulator's trace readers do not keep session ids (the lcp reader keeps only the user id), and a request's first block is a poor proxy, since one first block covers 51% of traceA's requests. E5 reads sessions with its own loader (`analysis/trace_match.py`).

E1 measures average behaviour on real traffic and says nothing about worst cases. Those are the subject of E2 to E4.

**The model.** End times are inputs and do not react to hits, we model no scheduler, and the cache
is a single tree of equal-sized blocks. The mapping to SGLang and vLLM rests on reading their
source, not on measurements against a running engine. The plan's stretch goal A, cache-dependent
timing (end times computed from prefill and decode time, so that a miss keeps a request in flight
longer), was not done, so we cannot say whether the worst sequences survive once timing reacts to
the cache.

**Worst cases.** Apart from the exhaustive search on E3's smallest instance and the proved cycle
family, every adversarial ratio is a lower bound found by a heuristic search on small universes
(at most four sessions of depth 8), and more budget still raises them. E2's tables, E4, E6 and
E7 use a core grid; the plan's full grid was run as a check (Table B′), and changes no conclusion.

**Theory.** Hardness is shown for session-level eviction only; the block-level, prefix-closed case
is open. The lower-bound family does not use depth: its ratio is the paging bound counted in
sessions.

**Realism and the hardened policy.** The E5 pattern tests have little or no power on much of the
data, the attacker was tried on five of the six traces and two policies, and the hardened policy was not tried
under delayed reuse. The gaps of E4 to E6 are listed at the end of their chapter.

# References

- [Belady 1966] L. A. Belady. A study of replacement algorithms for a virtual-storage computer.
  *IBM Systems Journal* 5(2), 78–101, 1966.
- [Mattson 1970] R. L. Mattson, J. Gecsei, D. R. Slutz, I. L. Traiger. Evaluation techniques for
  storage hierarchies. *IBM Systems Journal* 9(2), 78–117, 1970. Bibliographic details confirmed
  on 10 Dec 2026. Its text could not be fetched; that it proves MIN optimal is as credited by
  Paschos et al. (arXiv:1912.12339, Thm 3.2).
- [bailian] J. Wang, J. Han, X. Wei, S. Shen, D. Zhang, C. Fang, R. Chen, W. Yu, H. Chen. KVCache
  Cache in the Wild: Characterizing and Optimizing KVCache Cache at a Large Cloud Provider. USENIX
  ATC '25, 465–482. Traces: <https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon>
- [Cherkasova 1998] L. Cherkasova. Improving WWW proxies performance with
  Greedy-Dual-Size-Frequency caching policy. HP Laboratories Technical Report HPL-98-69 (R.1), 1998.
- [CWMX12] M. Chrobak, G. J. Woeginger, K. Makino, H. Xu. Caching is hard — even in the fault
  model. *Algorithmica* 63, 781–794, 2012. Checked 10 Dec 2026 by search: strong
  NP-completeness for both cost models, forced and optional.
  <https://link.springer.com/doi/10.1007/s00453-011-9502-9>
- [fancy] Y. Liu, M. Yu, J. Yang. When Fancy Eviction Fails: Rethinking Cache Replacement For LLM
  Prefix Reuse. arXiv:2609.28870, 2026.
- [HK56] A. J. Hoffman, J. B. Kruskal. Integral boundary points of convex polyhedra. In H. W. Kuhn,
  A. W. Tucker (eds.), *Linear Inequalities and Related Systems*, Annals of Mathematics Studies 38,
  Princeton University Press, 1956, 223–246. That interval matrices are totally unimodular is a
  textbook fact (A. Schrijver, *Theory of Linear and Integer Programming*, Wiley, 1986, ch. 19).
  Details of both confirmed on 10 Dec 2026, from indexes and papers that cite them; neither
  text was read.
- [madsys] harvardMadsys/2026_prefixcache: the freeinference and chutes traces.
  <https://huggingface.co/datasets/harvardMadsys/2026_prefixcache>
- [Mooncake] R. Qin, Z. Li, W. He, J. Cui, F. Ren, M. Zhang, Y. Wu, W. Zheng, X. Xu. Mooncake:
  Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM
  Chatbot. USENIX FAST '25, 155–170. Traces:
  <https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release>
- [prefixsim] PrefixSim, <https://github.com/cacheMon/PrefixSim>, commit 160d5f8.
- [randomization] F. Wu, S. Silwal, Q. Zhang. Randomization Boosts KV Caching, Learning Balances
  Query Load: A Joint Perspective. ICLR 2026. arXiv:2601.18999. Details as recorded in
  `docs/references_check.md`.
- [ST85] D. D. Sleator, R. E. Tarjan. Amortized efficiency of list update and paging rules.
  *CACM* 28(2), 202–208, 1985. Bibliographic details checked; the theorem statement was confirmed
  only from secondary sources.
