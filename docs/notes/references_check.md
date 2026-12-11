# Reference check

This file checks every reference the proposal and the E1 write-up rely on. Each one was checked
against its source on 2026-12-04, and the results are here for Nishumbh to approve.

Method: each entry was opened at its primary source, such as an arXiv abstract or HTML page, a
publisher or USENIX page, Crossref metadata for the DOI, a GitHub README or CITATION.cff, or the
dataset card. PrefixSim was checked in the local clone at `external/PrefixSim`, commit 160d5f8.
No detail below is filled in from memory. A field that no source confirmed is left blank.
Every URL was accessed on 2026-12-04.

Out of scope: the vLLM/SGLang source-line citations in `docs/delayed_reuse.md` were already
confirmed under N8.

Status legend:
- **verified**: the details and the claim are confirmed.
- **corrected**: the source was found but the details differ, so a corrected entry is given.
- **incomplete**: our citation lacks fields, so a complete entry is given.
- **needs citation**: a claim is made without a reference, so a source is proposed.
- **claim wrong**: the source does not support what we attribute to it.
- **unverified**: the source could not be reached or does not confirm the claim.

| # | Reference as cited | Where cited (file:line) | Claim we attribute | Source checked (URL, accessed) | Correct details (authors; title; venue; year) | Claim supported? | Status |
|---|---|---|---|---|---|---|---|
| 1 | `prefixsim`: "PrefixSim: simulator, policies and cost models." github.com/cacheMon/PrefixSim | proposal.tex:173 (bibitem). Named, not `\cite`d, at :37, :96, :134, :154. Pinned commit in prefixsim_parity.md:21 | A prefix-cache simulator with eviction policies and cost models; pinned at commit 160d5f8 | https://github.com/cacheMon/PrefixSim (2026-12-04); https://github.com/cacheMon/PrefixSim/commit/160d5f81724dd9ec28b10d6abb64615e6adbb332 (2026-12-04); local external/PrefixSim/README.md | Software: cacheMon; PrefixSim; GitHub; commit 160d5f8 ("docs: describe --report-interval"). The README asks users to cite the paper in row 4 | Yes. The README says "A fast simulator for the KV-block prefix cache of LLM serving engines", lists the policies, and has `--cost-model`. Commit 160d5f8 exists and is the local HEAD | verified |
| 2 | `bailian`: "Qwen-Bailian anonymised usage traces." github.com/alibaba-edu/qwen-bailian-usagetraces-anon | proposal.tex:175 (bibitem). Named at :37. "16 tokens in the main traces" at :47 | Trace source; 16-token blocks | https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon (2026-12-04); https://www.usenix.org/conference/atc25/presentation/wang-jiahao (2026-12-04); local external/bailian/README.md | Jiahao Wang, Jinbo Han, Xingda Wei, Sijie Shen, Dingyan Zhang, Chenguang Fang, Rong Chen, Wenyuan Yu, Haibo Chen; "KVCache Cache in the Wild: Characterizing and Optimizing KVCache Cache at a Large Cloud Provider"; USENIX ATC '25, pp. 465–482; July 2025 | Yes. The README says "Group tokens into 16-token blocks", and the files are `qwen_*_blksz_16.jsonl` | incomplete |
| 3 | `madsys`: "harvardMadsys/2026\_prefixcache: the freeinference and chutes traces." | proposal.tex:177 (bibitem). Not `\cite`d | The dataset holds freeinference and chutes | https://huggingface.co/datasets/harvardMadsys/2026_prefixcache (2026-12-04) | Dataset: harvardMadsys/2026_prefixcache, Hugging Face. The card's citation is the paper in row 4 | Yes. The card has `freeinference.lcp.zst` and `chutes.lcp.zst`, with 16-token blocks | verified |
| 4 | `fancy`: *When Fancy Eviction Fails*: "the trace study behind PrefixSim." No authors, venue, year or URL | proposal.tex:179 (bibitem). Not `\cite`d | The trace study behind PrefixSim | https://arxiv.org/abs/2609.28870 (2026-12-04); local external/PrefixSim/README.md "Citation" | Yiyu Liu, Minlan Yu, Juncheng Yang; "When Fancy Eviction Fails: Rethinking Cache Replacement For LLM Prefix Reuse"; arXiv:2609.28870 [cs.DC]; 2026 | Yes. The arXiv comments field links the PrefixSim simulator and the 2026_prefixcache traces | incomplete |
| 5 | `randomization`: *Randomization Boosts KV Caching, Learning Balances Query Load*: "worst-case bounds and the randomised eviction rule." ICLR 2026 | proposal.tex:180 (bibitem); `\cite` at :141 | Gives worst-case bounds, the randomised eviction rule and hand-built worst cases | https://arxiv.org/abs/2601.18999 (2026-12-04); https://arxiv.org/html/2601.18999 (2026-12-04); https://proceedings.iclr.cc/paper_files/paper/2026/hash/8a1d8759bfaeaad3946798e65543c07c-Abstract-Conference.html (2026-12-04); OpenReview forum R7fv5NWfMm (ICLR 2026 Poster, via api2.openreview.net, 2026-12-04) | Fangzhou Wu, Sandeep Silwal, Qiuyi (Richard) Zhang; "Randomization Boosts KV Caching, Learning Balances Query Load: A Joint Perspective"; ICLR 2026 (poster); 2026; arXiv:2601.18999 | Mostly. Bounds: Thms 4–9. Rule: Algorithm 1 RLT. Hand-built worst cases: only for the L-LRU lower bounds (Thms 4–5). Thm 8 is a randomised (Yao) argument | corrected |
| 6 | `evolve`: "prefix-cache-evolve: a Python prefix-tree simulator with trace converters." No URL or authors | proposal.tex:182 (bibitem); `\cite` at :143. Copy in build_docx.py:204, :265 | Evolves policies, not workloads; a Python prefix-tree simulator with trace converters | https://github.com/ptuls/prefix-cache-evolve (2026-12-04); https://raw.githubusercontent.com/ptuls/prefix-cache-evolve/master/CITATION.cff (2026-12-04) | Paul Tune; "Prefix Cache Evolve", v0.1.0 (software); GitHub, https://github.com/ptuls/prefix-cache-evolve; released 2026-06-09 | Yes. It is a Python package with a deterministic prefix-tree simulator and converters for Qwen-Bailian, Mooncake and others. LLM-guided evolution of admission and eviction policies; workloads are fixed scenarios | incomplete |
| 7 | Not cited: "linear in the worst case for LRU" | proposal.tex:115 | LRU's worst-case competitive ratio grows linearly | https://api.crossref.org/works/10.1145/2786.2793 (2026-12-04); https://www.cs.cmu.edu/afs/cs/user/sleator/www/papers/Amortized-Efficiency.htm (2026-12-04); https://ar5iv.labs.arxiv.org/html/cs/0205038 (2026-12-04, intro); https://arxiv.org/html/2601.18999 Thm 4 (2026-12-04) | Daniel D. Sleator, Robert E. Tarjan; "Amortized efficiency of list update and paging rules"; Communications of the ACM 28(2):202–208; Feb 1985; doi:10.1145/2786.2793 | Yes, but in different quantities. Classical paging: a factor of k, the cache size (S–T, as stated by Fiat et al.). Prefix tree: L-LRU lies between B_i − ℒ + 1 and B_i − ℒ + 2 (ICLR Thm 4), so it is linear in B_i − ℒ | needs citation |
| 8 | Not cited: "logarithmic for the randomised rule" | proposal.tex:115–116 | The randomised rule's worst-case ratio grows logarithmically | https://api.crossref.org/works/10.1016/0196-6774(91)90041-V (2026-12-04); https://arxiv.org/abs/cs/0205038 (2026-12-04); https://ar5iv.labs.arxiv.org/html/cs/0205038 (2026-12-04); https://arxiv.org/html/2601.18999 Thms 6, 8 (2026-12-04) | Amos Fiat, Richard M. Karp, Michael Luby, Lyle A. McGeoch, Daniel D. Sleator, Neal E. Young; "Competitive paging algorithms"; Journal of Algorithms 12(4):685–699; Dec 1991; doi:10.1016/0196-6774(91)90041-V | Yes. Classical: marking is 2H_k-competitive (Thm 1) and no randomised algorithm beats H_k (Cor. 5), so it is logarithmic in k. Prefix tree: RLT is Θ(log(B_i − ℒ)) (ICLR Thm 6), with a matching lower bound (Thm 8) | needs citation |
| 9 | Not cited: "Belady is the offline optimum: it knows the future, so no real policy can beat it" | e1_findings.md:51; also :61, :122 (table header), :228 | Belady is optimal, so it is an upper bound on every policy, under uniform and weighted cost | https://api.crossref.org/works/10.1147/sj.52.0078 (2026-12-04); https://api.crossref.org/works/10.1147/sj.92.0078 (2026-12-04); https://arxiv.org/pdf/1912.12339 §3.1.2, Thm 3.2 (2026-12-04); local external/PrefixSim/libCacheSim/libCacheSim/cache/eviction/Belady.c and BeladyCompute.c; local scripts/e1_prefixsim.py:41,44 and scripts/e1_compare_plots.py:246,255 | L. A. Belady; "A study of replacement algorithms for a virtual-storage computer"; IBM Systems Journal 5(2):78–101; 1966; doi:10.1147/sj.52.0078. Optimality proof: R. L. Mattson, J. Gecsei, D. R. Slutz, I. L. Traiger; "Evaluation techniques for storage hierarchies"; IBM Systems Journal 9(2):78–117; 1970; doi:10.1147/sj.92.0078 | Under uniform cost only (see note 9). Under the weighted cost, E1 uses `belady_compute`, a sampled heuristic that is not an optimum | needs citation |
| 10 | Not cited: GDSF ("cost-aware policy") | e1_findings.md:22, :122, :131, :142 | GDSF is the Greedy-Dual-Size-Frequency policy, from the GreedyDual family | https://eclass-b.uoa.gr/modules/document/file.php/D245/2015/HPL-98-69R1_GDS.pdf (mirror, 2026-12-04; hpl.hp.com refused the connection); https://www.usenix.org/conference/usits-97/cost-aware-www-proxy-caching-algorithms (2026-12-04); https://arxiv.org/abs/cs/0205044 and https://ar5iv.labs.arxiv.org/html/cs/0205044 (2026-12-04); local external/PrefixSim/README.md (`gdsf_compute`) | GDSF: Ludmila Cherkasova; "Improving WWW Proxies Performance with Greedy-Dual-Size-Frequency Caching Policy"; HP Laboratories Technical Report HPL-98-69 (R.1); Nov 1998. GDS: Pei Cao, Sandy Irani; "Cost-Aware WWW Proxy Caching Algorithms"; USENIX Symposium on Internet Technologies and Systems (USITS 97), Monterey, CA; Dec 1997. GreedyDual: Neal E. Young; "The K-Server Dual and Loose Competitiveness for Paging"; Algorithmica 11(6):525–541; 1994 | Yes. Cherkasova calls GDSF "an improvement of Greedy-Dual-Size algorithm" and credits GreedyDual to Young. E1 runs libCacheSim's `gdsf_compute` variant | needs citation |
| 11 | `random_leaf.py` docstring (origin/tejas/policies): Wu, Silwal, Zhang; ICLR 2026; arXiv 2601.18999; Algorithm 1; Θ(log(K − L)) (Theorem 6) against Θ(K − L) for leaf LRU; authors' code KVRouting, radix_cache_lrt.py | origin/tejas/policies:src/prefixadv/policies/random_leaf.py:1–14 | As cited | https://arxiv.org/html/2601.18999 (2026-12-04); https://github.com/fzwark/KVRouting (2026-12-04); https://github.com/fzwark/KVRouting/blob/main/sglang-0.4.6/python/sglang/srt/mem_cache/radix_cache_lrt.py (2026-12-04) | As in row 5. Algorithm 1 is "RLT" (Randomized Leaf Token). Theorem 6: "RLT is Θ(log(B_i − ℒ))-competitive". Theorem 4: L-LRU lies between B_i − ℒ + 1 and B_i − ℒ + 2 | Yes, with a notation caveat (note 11) | verified |

## Notes

2. **bailian (incomplete).** The URL is right, but the README asks users of the traces to cite
   the ATC '25 paper, and our bibitem leaves it out. The 16-token claim at proposal.tex:47 is
   confirmed for the four Bailian traces, and the 2026_prefixcache card also gives 16-token
   blocks.
4. **fancy (incomplete).** The bibitem has no authors, venue, year or URL. The full citation comes
   from PrefixSim's README "Citation" block and matches the arXiv abstract page (v1 24 Sep 2026,
   v3 7 Nov 2026). The same paper is the citation that PrefixSim and the 2026_prefixcache card ask
   for, so rows 1 and 3 need no paper of their own.
5. **randomization (corrected).**
   - The full title has the subtitle ": A Joint Perspective". Authors and the arXiv id were
     missing. The venue is confirmed as an ICLR 2026 poster (OpenReview R7fv5NWfMm, ICLR
     proceedings page).
   - "Hand-built worst cases" holds for the L-LRU lower bounds. Theorems 4 and 5 query explicit
     paths that share an ℒ − 1 prefix "in a loop".
   - The randomised lower bound (Theorem 8) samples paths uniformly at random and applies Yao's
     principle, so it is not one hand-built sequence. The proposal's sentence at :141 is fine if
     "hand-built worst cases" is read as LRU's.
6. **evolve (incomplete).**
   - The source is ptuls/prefix-cache-evolve, with authorship from its CITATION.cff ("If you use
     this benchmark, please cite this repository"). No paper is linked.
   - "Evolves policies" is confirmed. "Not workloads" rests on negative evidence: the README
     describes fixed, hand-designed scenarios, and nothing in it evolves traces.
7. **Linear for LRU (needs citation).**
   - The Sleator–Tarjan abstract says only that LRU differs from MIN "by a factor that depends on
     the size of fast memory" and that "no on-line paging algorithm has better amortized
     performance". The scanned full text could not be read, so no S–T theorem number is given.
   - The factor k (LRU and FIFO are k-competitive, and no deterministic algorithm does better) is
     stated, with S–T credited, in the introduction of Fiat et al. (row 8).
   - In the prefix-tree setting the bound is linear in B_i − ℒ, not in k: B_i is the cache
     capacity and ℒ is the minimum complete path length (ICLR Thm 4). The proposal should cite
     both.
8. **Logarithmic for the randomised rule (needs citation).**
   - Classical paging: H_k ≤ ratio ≤ 2H_k for marking (Fiat et al. Thm 1, Cor. 5), so the bound
     is logarithmic in k.
   - Prefix tree: Θ(log(B_i − ℒ)) for RLT (ICLR Thm 6), and no randomised eviction does better
     (Thm 8).
   - The proposal should cite Fiat et al. and the ICLR paper, and say "in K − L" if its K and L
     mean B_i and ℒ.
9. **Belady (needs citation; e1_findings wording needs a qualifier).**
   - *Model.* MIN (evict the block whose next use is furthest away) minimises misses for
     unit-size, uniform-cost pages under demand paging. Paschos et al. (arXiv:1912.12339,
     Thm 3.2) credit the classical proofs to Mattson et al. 1970, among others. The Mattson text
     itself was not opened, only its Crossref record.
   - *Uniform cost (E1 §1–2).* E1's `belady` is libCacheSim `Belady.c`, an exact priority queue on
     next access time. PrefixSim counts every cached block of a request as a hit, even after a
     miss (doc/design.md, "A block after a miss still counts"), and lets any block be evicted.
     Each block access is then a classical paging request, and compute saving equals hit ratio.
     So "offline optimum" holds there.
   - *Weighted cost (E1 §3, the "Belady" column at e1_findings.md:122).* E1 runs `belady_compute`
     (scripts/e1_prefixsim.py:44; plotted under the "Belady (offline best)" label at
     scripts/e1_compare_plots.py:38). `BeladyCompute.c` samples 128 objects ("n-sample=128") and
     evicts the one with the largest reuse distance / cost. `EXACT_Belady` is commented out.
   - That rule is a sampled heuristic, and neither PrefixSim's docs nor any source checked here
     claims it is optimal under weighted cost. So "no real policy can beat it" is not guaranteed
     there, and the "0 violations" at :228 is an empirical result under the weighted cost.
   - *Proposed qualifier* for e1_findings.md:51: "Belady is the offline optimum under uniform cost
     (Belady 1966; Mattson et al. 1970). Under the weighted cost, the column is PrefixSim's
     `belady_compute`, a sampled future-aware heuristic, not a proven optimum."
10. **GDSF lineage (needs citation).**
    - The GDSF report was read from a course-site mirror, because hpl.hp.com refused the
      connection. Title, author, number and date are from its title page.
    - Cherkasova cites GreedyDual as "[Young91]". The journal version checked here is Algorithmica
      1994, and the 1991 item was not identified.
    - Young's GreedyDual is k/(k − h + 1)-competitive for weighted caching (Cor. 2.3).
    - The pages of the Cao–Irani paper could not be confirmed from the USENIX pages and are left
      blank.
    - E1 runs libCacheSim's `gdsf_compute`, a compute-weighted variant. No source for that variant
      beyond the PrefixSim README link was checked.
11. **random_leaf docstring (verified, notation caveat).**
    - Authors, ICLR 2026, arXiv 2601.18999, "Algorithm 1 RLT" and "Theorem 6 … Θ(log(B_i − ℒ))"
      all match the paper. The KVRouting repo is linked from the paper and the ICLR page. Its
      `radix_cache_lrt.py` clears all marks and redraws from every leaf when there is no unmarked
      leaf, as the docstring says.
    - The paper writes B_i and ℒ, not K and L, and ℒ is the *minimum* complete path length.
    - The leaf-LRU Θ(B_i − ℒ) is from Theorem 4 (with Theorem 5 for batches), not Theorem 6. The
      docstring does not claim otherwise.
    - No file in this branch defines L, so whether our L means ℒ is open (question 1).

## Proposed bibliography

Rows 1 and 3 keep their URLs. The other entries carry only the fields shown in the table, and
the needs-citation rows are included as proposed sources.

```latex
\begin{thebibliography}{99}
  \raggedright
  \bibitem{prefixsim} PrefixSim: a simulator for the KV-block prefix cache of LLM serving
    engines. \url{https://github.com/cacheMon/PrefixSim}, commit 160d5f8.
  \bibitem{fancy} Y.~Liu, M.~Yu and J.~Yang. \emph{When Fancy Eviction Fails: Rethinking Cache
    Replacement For LLM Prefix Reuse}. arXiv:2609.28870, 2026.
    \url{https://arxiv.org/abs/2609.28870}
  \bibitem{bailian} J.~Wang, J.~Han, X.~Wei, S.~Shen, D.~Zhang, C.~Fang, R.~Chen, W.~Yu and
    H.~Chen. \emph{KVCache Cache in the Wild: Characterizing and Optimizing KVCache Cache at a
    Large Cloud Provider}. USENIX ATC '25, pp.~465--482, July 2025. Traces:
    \url{https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon}
  \bibitem{madsys} harvardMadsys/2026\_prefixcache: the freeinference and chutes traces.
    \url{https://huggingface.co/datasets/harvardMadsys/2026_prefixcache}
  \bibitem{randomization} F.~Wu, S.~Silwal and Q.~Zhang. \emph{Randomization Boosts KV Caching,
    Learning Balances Query Load: A Joint Perspective}. ICLR 2026. arXiv:2601.18999.
  \bibitem{evolve} P.~Tune. \emph{Prefix Cache Evolve}, version 0.1.0, 2026.
    \url{https://github.com/ptuls/prefix-cache-evolve}
  \bibitem{sleator} D.~D.~Sleator and R.~E.~Tarjan. Amortized efficiency of list update and
    paging rules. \emph{Communications of the ACM} 28(2):202--208, 1985.
  \bibitem{fiat} A.~Fiat, R.~M.~Karp, M.~Luby, L.~A.~McGeoch, D.~D.~Sleator and N.~E.~Young.
    Competitive paging algorithms. \emph{Journal of Algorithms} 12(4):685--699, 1991.
  \bibitem{belady} L.~A.~Belady. A study of replacement algorithms for a virtual-storage
    computer. \emph{IBM Systems Journal} 5(2):78--101, 1966.
  \bibitem{mattson} R.~L.~Mattson, J.~Gecsei, D.~R.~Slutz and I.~L.~Traiger. Evaluation
    techniques for storage hierarchies. \emph{IBM Systems Journal} 9(2):78--117, 1970.
  \bibitem{young} N.~E.~Young. The $k$-server dual and loose competitiveness for paging.
    \emph{Algorithmica} 11(6):525--541, 1994.
  \bibitem{gds} P.~Cao and S.~Irani. Cost-aware WWW proxy caching algorithms. USENIX Symposium
    on Internet Technologies and Systems (USITS 97), Monterey, CA, December 1997.
  \bibitem{gdsf} L.~Cherkasova. Improving WWW proxies performance with Greedy-Dual-Size-Frequency
    caching policy. HP Laboratories Technical Report HPL-98-69 (R.1), November 1998.
\end{thebibliography}
```

## Open questions for Nishumbh

1. Does our L mean the paper's ℒ, the minimum complete path length? If it does, the proposal and
   the docstring can say "K − L, with K = B_i". If not, the comparison at proposal.tex:115 needs
   restating.
2. Proposal.tex:115–118 compares growth over sequence lengths 10–40 at a fixed K = 6, but both
   bounds are in k (or K − L), not in sequence length. For that comparison to test the bounds, E2
   would have to vary K − L.
3. Rows 1–4 are bibitems with no `\cite` in the text. Should the proposal cite them where the
   traces and PrefixSim are named (:37, :47, :96)?
4. `docs/proposal/build_docx.py:204,265` repeats the bibliography text and would need the same
   fixes. It was not edited.

Approved by Nishumbh: [ ] (date: )
