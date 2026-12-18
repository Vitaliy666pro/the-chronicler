# Old and new implementation: like-for-like validation

The old side is the upstream repository at `8c3e578` with its saved files from
2026-10-10. The new side is this package's `chronicler eval replay` on the same frozen
artifacts. No model or embedding request was made for this comparison.

| Check | Old result | New result | Difference |
|---|---|---|---:|
| Retrieval, vector (5 metrics) | Recall@5 0.647, Recall@10 0.750, Hit@5 0.923, Hit@10 0.962, MRR 0.701 | identical | 0 |
| Retrieval, hybrid (5 metrics) | 0.276 / 0.513 / 0.538 / 0.769 / 0.479 | identical | 0 |
| Retrieval, FTS (5 metrics) | 0.167 / 0.237 / 0.385 / 0.462 / 0.230 | identical | 0 |
| Flash High, original prompt | 26/26 found, 4/4 refusals, 0 unverified, median $0.0026, 10.6 s | identical | 0 |
| Pro High, original prompt | 26/26 found, 3/4 refusals, 0 unverified, median $0.0077, 17.3 s | identical | 0 |
| Pro Low, original prompt | 25/26 found, 2/4 refusals, 1 unverified, median $0.0070, 13.8 s | identical | 0 |
| Flash High, prompt-edit rerun | 26/26 found, 4/4 refusals, 0 unverified, median $0.0028, 9.6 s | identical | 0 |
| Adversarial machine checks | 10/10 passed | 10/10 passed | 0 |
| Flags re-derived from cited ids and verdict | 120 answer records, 0 mismatches | 120 records, 0 mismatches | 0 |

The six-decimal totals and p90 values also match in `benchmark.json`; the old summary
functions were run directly on the four original answer JSONLs for this check. The
vector and hybrid CSV files are byte copies of the original rankings; FTS was
regenerated from the original local index. The `unverified` column is the stored count
from the earlier parser; the answer prose was redacted, so it cannot be recomputed with
the fixed citation parser now in the repository.

The old narrative table's vector Recall@5 value of 0.63 is a documentation drift: both
the old metric function on the saved ranking and the new replay return **0.6474**.
The new README reports the artifact value.

**Not compared:** new live model answers, prompt following, or subjective factuality.
A model answer is stochastic, and a paid API rerun is explicitly outside this
refactoring. The new code's model loop, citations, SQL wall, tools, cache and search are
covered by unit/smoke tests using fake clients and an offline hashed-bag embedder.
The old full test suite passed 983 tests; the extracted suite passed 76 with one expected
skip because the full corpus is not redistributed.
