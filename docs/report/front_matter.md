## Abstract

Large language model (LLM) servers keep the key/value (KV) cache of shared prompt prefixes so that later requests can skip recomputing them, and an eviction policy decides which cached blocks to drop when memory runs out. Published work evaluates these policies on average traffic or on hand-built worst cases. We instead ask which request sequences make a policy pay the most relative to the optimal offline schedule (OPT), and whether real traffic contains them. We build a prefix-tree cache simulator with overlapping, pinned requests; six OPT solvers and bounds that cross-check one another; and five adversarial search methods that maximise the cost ratio against OPT. The simulator agrees with PrefixSim within 0.025 in compute saving on real-trace slices once the cache holds the blocks in flight. The search shows that LFU is by far the most exploitable policy: its worst ratio grows linearly with sequence length, to 19.3 at length 80. LRU, FIFO and a cost-aware policy stay below 2.6, and randomised eviction is the hardest to exploit. Delayed reuse, as in SGLang and vLLM, raises LRU's worst ratio from 2.2 to 3.6. We prove that on-demand eviction is optimal, that session-level eviction is strongly NP-hard, that OPT is a linear program with integral optimum when any unpinned block may be evicted, and a lower-bound family on which LRU's ratio tends to (K − s)/D. A hardened LFU cuts LFU's worst ratio from 8.73 to 2.44 at no average cost on real traces.

*Keywords:* KV cache, prefix caching, cache eviction, competitive analysis, adversarial search, offline optimum

## Introduction

When an LLM serves a request, it computes a key/value (KV) tensor for every token of the prompt. Many prompts share a prefix (a system prompt, a conversation so far, a document), so serving engines keep those tensors in a cache, in fixed-size blocks of 16 tokens, and a request that shares a prefix with an earlier one skips recomputing it (Kwon et al., 2023; Zheng et al., 2024). Because a block is only useful if every block before it is present, the cache is a prefix tree: a block can stay only if its parent stays, blocks in use by a running request are pinned, and only unpinned leaves can be evicted. When the cache is full, the eviction policy chooses which leaf to drop. A poor choice forces recomputation later, which costs GPU time and latency.

Studies of this problem measure policies on average production traffic (Liu et al., 2026; Wang et al., 2025) or give hand-built worst cases (Wu et al., 2026). Neither says how badly a given policy can be made to behave on a given cache, or what a bad request sequence looks like. We answer this with an automated adversary. For a request sequence σ and cache size K, we measure the cost ratio ρ(σ) = cost_policy(σ, K) / cost_OPT(σ, K), where OPT is the cheapest eviction schedule when the whole sequence is known in advance. The adversary searches for sequences that make ρ large, every candidate is scored against the exact optimum, and the worst sequences found are analysed, looked for in real traces and used to harden a policy.

This report makes the following contributions.

1. **Exact scoring at scale.** A simulator for a prefix-tree cache with overlapping, pinned requests and two reuse models (immediate, and delayed until the computing request ends), and six OPT solvers that check one another: a state-space dynamic program (DP), a gap integer program (ILP) that needs at most one variable per block access instead of one per block and request, LP bounds, a per-step ILP, a SAT formulation and brute force.
2. **Theory.** On-demand eviction loses nothing (Theorem 1); session-level eviction is strongly NP-hard (Theorem 2); with unrestricted eviction, OPT is a linear program with an integral optimum and so polynomial (Section 3.1); and a lower-bound family on which LRU's ratio tends to (K − s)/D for any linear cost, proved for the prefix-closed cache (Theorem 3).
3. **Worst cases, measured.** Five search methods compared on equal budgets (E3), worst ratios for six policies over a grid of 3,744 instances and the plan's full grid of 24,192 (E2), the effect of overlap and of delayed reuse (E7), and the common features of the worst sequences (E4).
4. **Realism and a fix.** Validation against PrefixSim on six real traces (E1), a search for the worst-case patterns in those traces together with two attacker models (E5), and a hardened LFU that removes LFU's worst cases at no average cost (E6).

The report is organised as follows. The next chapter defines the model and the OPT solvers, and the theory chapter gives the proofs. E1 validates the simulator on real traces, and a short chapter measures delayed reuse on the same traces. The adversarial chapter covers the policies, the search methods, E2, E3, E7 and the lower-bound family; the following chapter covers E4 to E6; and a chapter on stretch goal B studies caches with unrestricted eviction. Limitations, conclusions and team contributions close the report.

### Connection to the course

The project draws on most topics of the course. Table F maps each one to where it is used.

| Course topic | Where it is used in this report |
|---|---|
| Complexity analysis | The state counts and search-space sizes given below the table |
| Core data structures | The prefix tree of cached blocks, and the incrementally maintained set of evictable leaves |
| Heuristic search | Local search with restarts, beam search |
| Adversarial search | The adversary formulation; Monte Carlo tree search (UCT with a best-value backup); the oblivious adversary for randomised policies |
| Constraint satisfaction | Legal sequences: the pinned set must fit in K at every start, enforced move by move |
| Optimisation | The per-step and gap ILPs, their LP relaxations and rounding bounds; total unimodularity (Section 3.1) |
| Reductions | Theorem 2's reduction from offline caching with multi-size pages |
| SAT and NP-completeness | The SAT decision solver for OPT; strong NP-hardness of session-level eviction |
| Dynamic programming | The OPT DP over cache states, one step per request |

*Table F. Course topics and where they appear.*

**Complexity in brief.** A universe of m sessions of depth D below a shared prefix of length s has N = mD + s blocks. A prefix-closed cache state is fixed by how much of the shared prefix and of each session is resident, so the DP's frontier has at most (s + 1) + (D + 1)^m states. This is polynomial in depth but exponential in the number of sessions: 125 states on the 3 × 4 instance, against 117,649 on 6 × 6, which is why the DP is fast on the first and unusable past about 48 blocks. A sequence of n requests over the moves (block, duration) has (N · |durations|)^n candidates. Exhaustive search is therefore limited to short sequences, and relabelling sessions divides the count by about m! (on three sessions of depth 2 at length 6, 6^6 = 46,656 sequences become 7,808 legal representatives). The per-step ILP needs one binary variable per block and request, N · n in all, while the gap ILP needs at most one per block access, for the gaps between a block's uses: on a 2,000-request Bailian slice with 237,000 block accesses, 59,000 variables against 281 million.
