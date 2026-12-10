# Theory and complexity

Notation: a *schedule* chooses what stays resident. At each start the cache must hold the pinned
set Pin (which contains the request's path P), at most K blocks, and, in the prefix-closed model,
the parent of every resident block. A block enters only when a request for it starts. Instances
are those where Pin never exceeds K.

## 1. On-demand eviction loses nothing

**Theorem 1.** For every schedule A there is a schedule L that evicts only at a start, only when
space is needed and only as many blocks as needed (rule 8), with cost(L) ≤ cost(A).

*Proof.* A may evict at any time; only its resident set after each start matters for later hits.
L admits each request's path and evicts as follows, keeping the invariant R_L ⊇ R_A after every
start. Both start empty. At a start with path P, the invariant before the start means every block
L misses is also missed by A, so L pays no more than A.

Let U = R_L ∪ P and let R_A' be A's resident set after this start. R_A' ⊆ R_A ∪ P ⊆ U. If
|U| ≤ K, L keeps U. Otherwise |U| > K ≥ |R_A'|, so U \ R_A' is not empty. Take a deepest block b
in U \ R_A'. A child of b that lies in U is not in R_A', because R_A' is prefix-closed and does
not contain b. Since b is deepest, it has no child in U, so it is a leaf of U. It is not pinned,
because Pin ⊆ R_A'. So L may evict b. The set U − b still contains R_A', and we repeat until
|U| = K. ∎

**Holes.** The same argument with "any block of U \ R_A'" in place of "a deepest block".

**Version 2 (delayed reuse).** Strengthen the invariant: every block of R_A is in R_L and becomes
ready in L no later than in A (a block that is already ready counts as ready now). At a start, the
leading ready blocks of P in A are then ready in L, so L's hit length is at least A's and L pays
no more (rule 6; `docs/delayed_reuse.md`). Both then compute the blocks after their own hit
length. A block of P that is absent in A becomes ready in A at this request's end e; in L it is
absent too and gets e, or is already ready, or is pending and gets the earlier of e and its old
time (rule 11). A pending block that A computes again gets min(old time in A, e), and L's time is
at most that for the same reason. So the invariant holds after admission. For the eviction step: a
block that is pending at this start is on the path of an in-flight request, the one whose end is
its ready time, so it is in Pin and hence in R_A'. The block b that L evicts is outside R_A', so
it is neither pinned nor pending, and the step is unchanged. Ties follow rules 3 and 12: ends come
first, and simultaneous starts are taken one at a time in file order. ∎

*Numerical support:* `test_on_demand_eviction_loses_nothing`,
`test_holes_on_demand_eviction_loses_nothing` (`tests/test_opt.py`) and
`test_dp_equals_brute_force` (`tests/test_delayed.py`).

## 2. Session-level eviction is NP-hard

**Theorem 2.** If the unit of eviction is a whole session (a request needs its whole session
resident, and a session is kept or dropped as one), computing offline OPT is strongly NP-hard,
already with uniform block cost and one request at a time.

*Proof.* Reduce from offline caching with multi-size pages in the **bit model** with **forced**
caching: pages p of integer size s_p, a cache of size K ≥ max s_p that starts empty, every
requested page must be in the cache when it is served, and a miss on p costs s_p. (A page is
loaded when it is requested; loading it earlier at the same price never helps.) Chrobak,
Woeginger, Makino and Xu prove this strongly NP-complete [CWMX12]. Give each page p its own chain
of s_p blocks (a session), keep the capacity K, and turn the request sequence into requests for
whole chains, one at a time. Only the requested chain is pinned, and it fits because s_p ≤ K, so
every sequence is legal. Eviction removes whole chains, so a cache state is a set of pages of
total size at most K; the requested chain must be resident; and a miss costs s_p under uniform
block cost. Schedules and their costs correspond one to one. The output lists every block of every
requested chain, so its length is at most the number of requests times max s_p. That is
polynomial for instances whose sizes are polynomially bounded, which is enough because the source
problem is strongly NP-hard. ∎

The reduction gives the bit model only: a depth-based cost cannot make every session's
miss cost 1. Real systems that evict whole prompts exist (llama.cpp, `docs/real_systems.md`).

## 3. Block-level eviction

### 3.1 With holes, immediate reuse: polynomial

In the gap program (`src/prefixadv/opt/gap.py`) a block is forced to stay while it is pinned. No
request for it starts between two consecutive uses, so within a gap it is pinned for one run of
starts directly after the earlier use. What is left of the gap is again a run of consecutive
starts, and one variable y says whether the block stays resident over it (dropping it part of the
way costs the same miss and frees less). With holes the only constraints are, for each start t,
that the y covering t sum to at most K − F_t, where F_t ≥ 0 counts the pinned blocks, and
0 ≤ y ≤ 1. K − F_t is a non-negative integer on every instance where OPT is defined. Every column
of the capacity rows has its ones in consecutive rows: the matrix is an interval matrix, which is
totally unimodular, and adding the bound rows keeps it so. By Hoffman and Kruskal [HK56] a totally
unimodular system with integer right-hand sides has only integral vertices, so the linear
programming relaxation already gives OPT, in polynomial time. ∎

Version 2 needs no statement here: it is defined for prefix-closed caches only (rule 14).

### 3.2 Leaf-only (prefix-closed): open

We have neither a hardness proof nor a polynomial algorithm.

- The prefix rows (a child is kept only if its parent is) break the interval structure. On 3,000
  small random cases without overlap and 3,000 with it (`random_case` in `tests/reference.py`, at
  most 12 requests), the LP optimum was below OPT in 15% and 14%, by up to 17% and 16% of OPT.
- Exact solving gets expensive with size (`docs/opt_solvers.md`): the DP is unusable past about
  48 blocks, and on three real slices with 34,015 to 60,657 variables the gap ILP did not finish
  within 60 s (on 6,251 variables it took 2.2 s).
- Yet on the seven real-slice settings listed there, the LP lower bound and its rounded upper
  bound met on six and were 0.005% apart on the seventh. On its larger random benchmark sequences
  they were within 1%. This is not true of tiny instances (first point). Hard instances, if they
  exist, were not common in what we tried.

## 4. A lower-bound family for LRU

**The cycle family** (`src/prefixadv/analysis/lower_bound.py`). m ≥ 2 sessions of depth D ≥ 1
below a shared prefix of length s ≥ 0; cache K = s + (m − 1)D; request the full paths of sessions
1, …, m, 1, …, m, … one at a time, n ≥ m requests. Let P be the cost of the prefix, S the cost of
one session's D blocks, and c(d) = a + bd with a, b ≥ 0, not both zero (so S > 0).

**Theorem 3.** In the prefix-closed model, cost_LRU = P + nS and cost_OPT = P + F·S, where
F = (m − 1) + ⌈(n − m + 1)/(m − 1)⌉. Hence cost_LRU / cost_OPT → m − 1 = (K − s)/D as n grows.

*Proof.* The prefix is pinned at every start, so it is paid once. From request m on, a request
needs D free slots and the cache is full. LRU takes them from the session used longest ago,
deepest block first, which is exactly the session requested next. So every request misses all D
of its session blocks.

*OPT, upper bound.* Belady's rule on whole sessions (evict the session used furthest ahead,
deepest block first) only ever removes leaves, so it is a legal schedule. It is classical paging
with m pages and m − 1 slots: it misses the first m − 1 requests and then once every m − 1
requests, F times in all.

*OPT, lower bound.* This is the part that does not follow from paging: a schedule here may keep
parts of sessions. Take any schedule. Call it a *saving* when a session block (not a prefix block)
of the request made at start u is still resident at its next use, start u + m. A block enters only
when requested, so it is then resident after each of the starts u + 1, …, u + m − 1. Savings exist
only for u = 1, …, n − m, and cost = P + nS minus the total value of the savings.

Mark the starts p_k = m + k(m − 1) for k = 0, …, q − 1, where q = ⌈(n − m)/(m − 1)⌉. If n = m then
q = 0, there are no savings and F = m = n, so assume n > m. The run u + 1, …, u + m − 1 of every
saving contains exactly one marked start. So the total saving is the sum over marked starts of
what the savings crossing it are worth.

At a marked start, the requested session fills D slots and the prefix s, leaving (m − 2)D slots
for the other m − 1 sessions, and only their blocks can be savings crossing it. Prefix closure
makes what each keeps a prefix of length h_i ≤ D, worth W(h_i) = c(s+1) + … + c(s+h_i). W is convex
because c is non-decreasing; extend it linearly between integers. A sum of convex functions on the
polytope {0 ≤ h_i ≤ D, Σh_i ≤ (m − 2)D} is largest at a vertex. A vertex has at most one h_i
strictly between 0 and D, and only if Σh_i = (m − 2)D; that h_i would then be a multiple of D.
So every h_i is 0 or D: at most m − 2 whole sessions. The savings crossing one marked start are
worth at most (m − 2)S.

The last marked start is crossed only by savings with u from (q − 1)(m − 1) + 1 to n − m. Write
n − m = q(m − 1) − r with 0 ≤ r < m − 1. That is m − 1 − r values of u, so m − 1 − r sessions,
and these savings are worth at most min(m − 2, m − 1 − r)·S.

The total saving is therefore at most S times q(m − 2) if r = 0, and q(m − 2) − r + 1 if r ≥ 1.
In both cases this equals n − F. So cost_OPT ≥ P + nS − (n − F)S = P + F·S. ∎

**Checks.** Two separate checks test the theorem against the code.

- *Check 1, the OPT formula (4,860 cases).* `scripts/check_theorem3.py` compares the formula with
  `opt_cost(method="gap")` with no disagreement: m from 2 to 7, D ∈ {1, 2, 3, 5}, s ∈ {0, 1, 3},
  costs (a, b) ∈ {(1,0), (0,1), (1,7)}, and every n from 1 to 5m. (For n < m the theorem does not
  apply; OPT then misses all n requests, which is what the code returns.) The DP, which does not
  use the gap program, agrees on the 3,429 of these cases with n ≥ m and at most 24 blocks.
- *Check 2, both closed forms (180 cases).* `scripts/lower_bound.py` and
  `tests/test_lower_bound.py` compare the LRU and OPT costs with the simulator and the exact
  solvers on a smaller grid (see "Lower-bound family for LRU" in the adversarial chapter).

**Prefix closure is needed.** With holes the formula is false for depth-dependent costs: a
schedule can keep the deep, expensive blocks of every session and drop the cheap shallow ones.
In 1,422 of the 4,860 cases holes OPT is strictly lower, for example 21 against 27 for m = 3,
D = 2, s = 0, c(d) = d, n = 15. So the family's ratio is a statement about leaf-only engines.

**What the family does not show.** Depth does not raise the ratio: a session of depth D behaves
as one page, and m − 1 = (K − s)/D is the paging bound counted in sessions. FIFO, LFU,
cost_aware and `hardened` also missed every session block of every request in all 4,860 cases.
With D = 1 it is the construction of [randomization], whose leaf-LRU bound K − L + 1 is m − 1
[ST85 for classical paging]. Whether partial paths, overlap or a depth-dependent cost can beat
m − 1 at large D stays open. E4's amplified sequences (`docs/m4_findings.md`) are candidates, but
they are measured, not proved.

The references cited here are in the list at the end of the report.
