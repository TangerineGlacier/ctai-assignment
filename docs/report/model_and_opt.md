# Problem, model and algorithms

Written 10 Dec 2026 from the proposal, plan §2 and §5, `docs/opt_solvers.md`,
`docs/delayed_reuse.md` and `docs/real_systems.md`. The eviction policies are described under
"Policies under test" (the hardened policy under E6), and references are listed at the end.

## The problem

LLM servers keep the key/value (KV) cache of prompt prefixes in fixed-size blocks (16 tokens in
our main traces), so a request that shares a prefix with an earlier one skips recomputing it. The
cache is a prefix tree. When it is full an eviction policy picks a block to drop, and a bad choice
forces recomputation later. Published work studies these policies on average traffic or on
hand-built worst cases. We ask which request sequences make a given policy pay the most relative
to the best schedule possible, and whether real traffic contains them. For a sequence σ and cache
size K we measure

ρ(σ) = cost_policy(σ, K) / cost_OPT(σ, K),

where OPT is the cheapest eviction schedule when all of σ is known in advance.

## Model

Requests are root-to-block paths in a prefix tree, each with an integer start and end time.

1. The cache holds at most K blocks.
2. It is prefix-closed: a block is resident only if its parent is.
3. Events are processed in time order; at equal times ends come before starts.
4. A request pins every block on its path from start to end; a pinned block cannot be evicted.
5. Its hit length is the number of leading blocks resident when it starts.
6. It pays c(d) = a + bd for each missed block at depth d, at its start.
7. At its start all its blocks become resident and pinned.
8. Eviction happens only at a start, only when space is needed, and only removes unpinned leaves.
   The policy chooses which.
9. If pinned blocks leave too little room, the shallowest missing blocks that fit are admitted;
   the rest are paid for and not cached.

The pinned set depends only on the timing, never on the policy. Generated instances keep it within
K, so rule 9 fires only on real traces.

**Version 2, delayed reuse.** A block admitted by a miss is *pending* until the request computing
it ends. A pending block takes one slot and is not a hit: a request that needs it pays again, and
it becomes ready at the earliest end among the requests computing it (rules 5′ and 10–14,
`docs/delayed_reuse.md`).

**Holes.** A variant without rule 2: any unpinned block may be evicted (stretch B, results in the
Stretch B chapter).

**Relation to real engines** (source checked 8 Dec 2026, `docs/real_systems.md`). The leaf-only
model with delayed reuse is a fair abstraction of SGLang, and the holes variant of vLLM, which
reuses at once. llama.cpp caches whole prompts and Transformers flushes its whole cache under
pressure; neither fits a block tree. We do not model schedulers: end times are inputs and do not
react to hits.

## Computing OPT

Several independent solvers check one another (`src/prefixadv/opt/`, `docs/opt_solvers.md`).

| solver | what it is | where we use it |
|---|---|---|
| DP | frontier of cache contents, one step per request | search loops, up to 24 blocks |
| gap ILP | one 0/1 variable per gap between two uses of a block | larger universes, trace slices |
| LP bounds | relaxation of the gap ILP plus rounding: lower ≤ OPT ≤ upper | traces too big to solve |
| per-step ILP, SAT, brute force | direct formulations | cross-checks |

The gap program rests on one observation: a block enters only on a request, so between two uses
the only decision is whether it stays until the next one. This shrinks the per-step program from
blocks × requests variables to about one per block access (on a 2,000-request Bailian slice,
59,000 against 281 million). At 3 × 4 with 20 requests the DP solves about 11,000 instances a
second and the gap ILP 440; at 6 × 6 the order reverses (13 against 1,283). Past about 48 blocks
the DP is unusable, while the gap ILP solves 128 sessions × depth 16 × 2,560 requests in 38 s.

On the seven real-slice settings in `docs/opt_solvers.md` (Mooncake [Mooncake] and Bailian traceA [bailian]) the LP
bounds met on six, which proves OPT there, and were 0.005% apart on the seventh. LRU paid 8–29%
more than OPT on them. That is small next to the ratios of the adversarial sequences below.
Version 2 is solved by the DP, the gap ILP and brute force, cross-checked on random instances.
