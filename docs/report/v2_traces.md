# Delayed reuse on real traces (version 2)

Written 10 Dec 2026 from `docs/e1_findings.md` ("Version 2: delayed reuse"); the runs are
`experiments/configs/e1_delayed.yaml` and `e1_mooncake_delayed.yaml`. The version 2 search
results (E7) are in the adversarial chapter, and the PrefixSim comparison under delayed reuse is
in `docs/prefixsim_parity.md`. The result files of these two runs are not in the checkout this
report was built from; the version 1 column agrees with the LRU rows of `e6.jsonl`.

LRU's compute saving, version 1 → version 2, with the cache as a multiple of the slice's peak
pinned blocks. The last column is the share of block accesses whose block was first computed by a
request still in flight, under our duration model (1 ms + 30 ms per output token).

| trace | 0.5× | 1× | 8× | accesses to a block still being computed |
|---|---|---|---|---|
| thinking | 0.301 → 0.237 | 0.446 → 0.376 | 0.484 → 0.439 | 5.2% |
| traceB | 0.351 → 0.304 | 0.414 → 0.375 | 0.526 → 0.503 | 2.4% |
| coder | 0.214 → 0.182 | 0.373 → 0.356 | 0.531 → 0.522 | 1.5% |
| traceA | 0.171 → 0.166 | 0.199 → 0.197 | 0.439 → 0.438 | 0.2% |
| chutes | 0.668 → 0.661 | 0.787 → 0.781 | 0.820 → 0.815 | |
| freeinference | 0.858 → 0.857 | 0.944 → 0.944 | 0.951 → 0.951 | |

Delayed reuse costs up to 0.07 of saving, mostly where requests are long and share prefixes while
running. A larger cache does not remove the loss, and the ranking of the policies is unchanged.
