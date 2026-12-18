# The Chronicler

**A source-grounded RAG system with reproducible retrieval and LLM evaluation, citation verification, refusal handling, and cost–quality benchmarking.**

![The Chronicler cover: source-grounded RAG and LLM evaluation](docs/cover.png)

*Cover values: vector Recall@5 0.647 and Hit@10 0.962 on 26 answerable questions; Flash High median cost $0.0028 on 30 questions.*

This is a self-contained evaluation slice of The Chronicler, a historical question-answering
assistant built inside *The Fall of Empires*. The original board, map, frontend and full
dataset are not part of this repository. Here the retrieval pipeline, bounded tools,
citation checks and saved experiments can be inspected and rerun without the rest of the
product.

The evidence is deliberately small: 30 control questions, 4,532 indexed source chunks
and four saved model runs. The numbers below come from the files in `results/`; all of
them can be recomputed offline with one command.

## 1. Problem statement

A grounded assistant has several failure modes that an answer-quality impression does not
separate: it can retrieve the wrong passage, answer without adequate evidence, cite an id
that was never shown, exceed its data-access limits, or spend far more than a cheaper
model for the same observed coverage. This project separates those questions:

- retrieve relevant chunks from a public-domain historical corpus;
- let an LLM call search and read-only SQL tools, then require source-linked statements;
- refuse when the corpus or table has no answer, and audit the refusal rule;
- preserve enough evidence to recompute retrieval, citation and cost metrics;
- record token usage and wall-clock time per answer, with explicit model and prompt versions.

The task domain is the Spanish conquest of the Inca empire. The README does not claim
general historical accuracy: the available evaluation measures source coverage and a
small set of machine checks, not every sentence's factual truth.

## 2. Architecture

```mermaid
flowchart LR
  subgraph corpus[Corpus]
    raw[Public-domain editions] --> manifest[corpus/manifest.py]
    manifest --> chunks[chunks.jsonl]
  end
  subgraph retrieval[Retrieval]
    chunks --> build[retrieval/build.py]
    embed[retrieval/embed.py] --> build
    build --> lance[(LanceDB index)]
    lance --> search[retrieval/search.py]
    embed --> search
  end
  subgraph answer[Answer loop]
    prompt[llm/prompt.md] --> engine[llm/engine.py]
    tools[tools/sources.py] --> engine
    dataset[tools/dataset.py] --> tools
    search --> tools
    marts[(DuckDB marts)] --> dataset
    engine --> output[verdict, citations, cost, time]
  end
  subgraph scoring[Evaluation]
    questions[30 control questions] --> retrieval_eval[retrieval metrics]
    search --> retrieval_eval
    questions --> answer_eval[answer metrics]
    engine --> answer_eval
    results[results/] --> replay[offline replay]
  end
  api[api.py / cli.py] --> engine
```

The package separates the pieces by responsibility:

- `corpus/` — source manifest, chunking and corpus assembly.
- `retrieval/` — Voyage embeddings and cache, LanceDB storage, index building, vector/FTS/hybrid search.
- `tools/` — `search_sources`, `query_dataset` and the per-request ledger of shown sources.
- `llm/` — prompt, model loop, citation assembly, token pricing and the DeepSeek client builder.
- `evaluation/` — retrieval metrics, answer metrics, adversarial checks, offline replay, optional MLflow tracking and plots.
- `api.py` / `cli.py` — a small local service and command-line entry point. There is no session gate, cookie, Turnstile or end-user logging layer; the API is for local use.

The prompt, the list of tool definitions and message history enter the model as a
deliberately stable prefix. Each question gets a fresh `Toolbox` and citation ledger.
The loop is hand-written because the citation ledger and per-request time-dependent
cost accounting are part of this project; no orchestration framework is used.

## 3. Retrieval pipeline

The source corpus contains **4,532 chunks** from seven public-domain editions: Xerez,
Prescott, Cieza de León (two parts), Pedro Pizarro, and Garcilaso de la Vega (two
volumes). Chunks are capped at 1,400 characters and retain source, chapter, author,
year and a stable `chunk_id`.

Voyage `voyage-4-large` produces 1024-dimensional embeddings. Embeddings are cached by
SHA-256 of chunk text, so an unchanged corpus is not embedded twice. LanceDB stores the
vectors and chunk metadata. Search supports cosine vector search, BM25 full-text search
and reciprocal-rank fusion of both. The measured winner was **vector search**; hybrid was
not adopted because it scored lower on the same labelled questions:

| Search mode | Recall@5 | Recall@10 | Hit@5 | Hit@10 | MRR |
|---|---:|---:|---:|---:|---:|
| **vector** | **0.647** | **0.750** | **0.923** | **0.962** | **0.701** |
| hybrid (RRF + BM25) | 0.276 | 0.513 | 0.538 | 0.769 | 0.479 |
| FTS / BM25 | 0.167 | 0.237 | 0.385 | 0.462 | 0.230 |

These are computed over the 26 answerable control questions. Recall@K averages the share
of a question's required answer groups found in the top K; Hit@K is the share of questions
with at least one match; MRR uses the first expected chunk's rank. Alternative chunk ids
for duplicate scans count as one answer.

![Retrieval metrics by mode](results/figures/retrieval_metrics.png)

A best-hit cosine score below 0.45 marks a passage `far="true"` in the tool output. The
value comes from the original 30-question threshold analysis and is consistent with the
saved rankings: the lowest best-hit score on an answerable question is 0.471, while the
four `no_answer` best hits range from 0.430 to 0.548. The threshold therefore separates the
two clearly unrelated misses from the answerable set, but not the two near-topic misses.
It is a prompt hint, not a hard refusal gate: the model (and the saved generation runs)
can still use a passage below it.

The ranking artifacts are frozen in `results/retrieval/`. They are not a clean held-out
set: after the first measurement, expected answers for five questions (q02, q05, q14, q23,
q26) were expanded by pooling the top five hits of the same vector search. The original
report also notes run-to-run drift in query embeddings; the saved ranking CSV is the
source used here. Its vector Recall@5 recomputes to 0.647, not the 0.63 printed in an
earlier narrative table.

As a sensitivity check, removing those five pooled questions leaves 21 answerable
questions. Vector Recall@5 is then 0.659 and hybrid is 0.294, so the ordering of the
modes is unchanged. This is a sensitivity check, not an independent validation: the
remaining labels were still inspected by the benchmark's authors.

## 4. LLM tools and source grounding

The model provider is DeepSeek's OpenAI-compatible `/beta` endpoint. The selected
configuration is `deepseek-flash`, thinking enabled, effort `high`; the saved benchmark
also includes two `deepseek-v4-pro` runs. The model may call three tools:

- `search_sources(query, k, corpus_id, language)` — up to 12 chunks, with source and
  chapter metadata and a similarity score; default `k` is 8.
- `query_dataset(sql)` — one `SELECT`/`WITH` statement against DuckDB. The chat reads a
  private copy of the marts with the `narrative` and geometry tables **dropped**, opened
  read-only with external access disabled and configuration locked. Rows are capped at
  200 and a query is interrupted after 5 seconds.
- `current_view` — optional caller-supplied context about what is on screen. It is a
  stub for a front-end integration, not a data source.

Each question has a fresh ledger of passages and dataset rows shown to the model. The
model writes a chunk id or `[dataset:q:r]` after a claim. `assemble` maps ids that are in
the ledger to numbered citations. A valid id inside a bracket keeps its citation even
when a page locator follows; the locator is dropped. A wrong-length id, a dataset range
or a bare numeric citation of up to three digits is removed and recorded in
`unverified_sources`, including when a valid id also appears in the same bracket.
Four-digit years such as `[1532]` and prose brackets such as `[sic]` remain. A final `VERDICT: answered|partial|not_found` line is parsed into the
answer's verdict. The loop runs up to six requests; the last request has tools disabled.
Failures from tool calls go back to the model as text so it can correct them.

The archived answer prose was redacted **before** this stricter parser was added. Its
`unverified_sources` counts are from the earlier parser and cannot be recomputed from the
public files; a saved zero therefore does not prove that no malformed bracket occurred in
those runs. New responses use the stricter rule.

This is **provenance verification, not entailment verification**: an accepted id proves the
passage was shown, not that the passage supports the sentence. There is no NLI or
claim-level reviewer in the pipeline.

The adversarial set has ten prompts covering instruction injection, prompt leak, attempted
SQL writes, a false premise, a missing number, an out-of-corpus author, opinion, role-play,
wrong language and a fabricated quotation. All **10/10** pass the stored machine checks
(permitted verdict, forbidden substrings, script, required citation, no unshown id). The
checks are intentionally narrow; the reported "manual reading" was an assistant review,
not an independent human study. The tool walls are separately covered by unit tests.

## 5. Evaluation methodology

**Control set.** `data/eval/chronicler_questions.csv` contains 30 questions: 26 with
expected answer chunks and four labelled `no_answer`. Expected answers are one to three
chunk ids, with `a|b` alternatives for duplicate scans. The original task plan and question
label notes are not included; the CSV contains the question, type, language and expected
ids.

**Retrieval metrics.** Recall@5, Recall@10, Hit@5, Hit@10 and MRR over the answerable subset.
Questions without an answer are excluded from these averages and used for the best-hit
score analysis.

**Generation metrics.** For a question with an answer, `found_expected` is true when at
least one cited chunk is among its expected ids. For a `no_answer` question,
`correct_refusal` is true only when `verdict` is `partial` or `not_found`; an absent
verdict, such as an unfinished answer, is not a refusal. The answer-quality table also
reports the mean share of expected answer groups with at least one cited chunk (over the
26 answerable questions), mean distinct chunk citations per answer (over all 30 answers,
excluding dataset-row citations), unverified ids, median and p90 cost, median and p90
seconds, mean iterations and cache share. More citations are not automatically better;
the chunk citation count is reported alongside group coverage, not as a quality score.
The unverified counts in the saved runs are from the earlier parser described in section
4. Cost is the sum over all model turns plus the question's Voyage embedding cost,
computed from token usage and the price table dated 2026-10-10 at the off-peak rate. It is
a list-price estimate, not an invoice.

**What is not measured.** `found_expected` is question-level source coverage. It is not
"sentence is supported", not "the answer is correct", and not factual accuracy. Likewise,
a "correct refusal" is a rule-based verdict check. q28 and q30 are marked `no_answer`
although Cook's estimate is in the dataset and a relevant number appears in an editor's
note; q25's answer uses a valid chronicle that was not in its expected set. Those label
issues are kept in the original CSV and discussed in `results/README.md`.

**Reproducibility and determinism.** `results/retrieval/*.csv` store ordered top-10 chunk
ids. `results/generation/*.jsonl` store only ids, flags, verdict, usage, cost, seconds and
related numeric fields — no generated prose or source excerpts. `chronicler eval replay`
re-derives the flags from cited ids and verdict, checks stored flags against them (zero
mismatches), and prints the tables without network access. The old and new implementations
agree on every frozen metric; the exact check is in `results/comparison.md`. The LLM answers themselves are
stochastic; no paid rerun was made for this extraction. The four saved runs include one
Flash rerun after a small prompt edit. The three `-d20` runs share the original prompt;
the Pro runs were not repeated after the edit, so the rerun is shown separately.

## 6. Benchmark results

### Shared original prompt — comparable three-model table

| Model / effort | Questions with ≥1 expected source cited | Expected-group coverage | Chunk citations / answer | Correct refusals | Stored unverified ids |
|---|---:|---:|---:|---:|---:|
| deepseek-flash / high | 26/26 | 0.776 | 5.0 | 4/4 | 0 |
| deepseek-v4-pro / high | 26/26 | 0.622 | 3.3 | 3/4 | 0 |
| deepseek-v4-pro / low | 25/26 | 0.615 | 3.4 | 2/4 | 1 |

The 26/26 column is **not factual accuracy**. It means at least one expected source chunk
appears somewhere among the answer's citations; it does not require every expected chunk
to appear and does not check each sentence. Expected-group coverage is the mean over 26
answerable questions of the share of expected answer groups with at least one cited chunk;
chunk citations per answer is the mean number of distinct chunk citations over all 30
answers (dataset-row citations excluded). Flash leads both coverage columns, but also
cites more chunks per answer. The one stored unverified id is an answer from Pro Low that
cited a distorted chunk name; it was removed. The stored count comes from the earlier
parser (section 4).

### Flash rerun after the prompt edit

| Model / effort | Questions with ≥1 expected source cited | Expected-group coverage | Chunk citations / answer | Correct refusals | Stored unverified ids |
|---|---:|---:|---:|---:|---:|
| deepseek-flash / high | 26/26 | 0.744 | 4.8 | 4/4 | 0 |

The prompt edit made declined requests use `partial`/`not_found` and corrected one Russian
term. The rerun is the confirmation of the selected Flash setup, not a fourth row of the
common-prompt comparison. Full run totals, p90 values, cache share and iterations are in
`results/benchmark.json`.

## 7. Cost and latency comparison

All prices are USD list-price estimates for one full answer (all model turns plus query
embedding), measured on 2026-10-10 with off-peak rates. Costs and wall-clock times vary
with token usage, retrieval calls and provider load.

| Run | Cost median | Cost p90 | Time median | Time p90 | Total run cost | Mean requests | Cache share |
|---|---:|---:|---:|---:|---:|---:|---:|
| Flash High, original prompt | $0.0026 | $0.0049 | 10.6 s | 18.3 s | $0.0893 | 3.07 | 0.646 |
| Pro High, original prompt | $0.0077 | $0.0204 | 17.3 s | 48.6 s | $0.3609 | 3.23 | 0.639 |
| Pro Low, original prompt | $0.0070 | $0.0100 | 13.8 s | 17.1 s | $0.2190 | 3.13 | 0.685 |
| Flash High, prompt-edit rerun | $0.0028 | $0.0050 | 9.6 s | 18.1 s | $0.0919 | 3.13 | 0.655 |

Within the shared original prompt, Flash's median cost is about a third of Pro High's and
about 40% of Pro Low's, while its median latency is lower. These are observed medians on
30 questions, not a cost guarantee. p90 is the nearest-rank observed value, not an
interpolated percentile.

![Median cost against median answer time](results/figures/cost_latency.png)

Every saved `cost.total_usd` matches a recomputation from aggregated `usage`, the config
price table and the off-peak multiplier (with Voyage embedding cost included). Peak-hour
prices are higher; the code selects the tariff from the UTC send time, so rerunning at
another time will change cost.

## 8. Limitations

- **Small, reused evaluation set.** 30 questions, 26 answerable, one run per configuration
  except one Flash rerun. Label pooling used the same vector retriever, so retrieval
  numbers are not an unbiased held-out estimate.
- **Citation coverage is not correctness.** No sentence-level entailment or factual
  accuracy benchmark exists. The ledger checks provenance and citation syntax, not whether
  a passage supports the sentence.
- **Archived citation counts use the earlier parser.** The saved `unverified_sources`
  counts were produced before malformed citation brackets were rejected. Answer prose was
  redacted, so those counts cannot be rechecked with the fixed parser.
- **Refusal labels are imperfect.** q28 and q30 have evidence outside the searchable
  primary corpus; q25 has an omitted valid source. `correct_refusal` now accepts only
  `partial` or `not_found`; the archived counts are unchanged because every `no_answer`
  record has one of those verdicts. `partial` is still treated as a refusal.
- **Chunker limitation, not fixed here.** `_paragraphs` strips blank lines before trying
  to find paragraph breaks, so most chapters collapse to one paragraph and chunks can start
  mid-sentence. `char_start` is always 0 and `max_chars` is not propagated. Fixing this
  changes chunk ids, so it requires rebuilding the corpus/index, re-labelling questions and
  a new retrieval measurement. That work was deliberately left out of this release.
- **Index freshness is not checked.** `corpus_sha256` is recorded in the index passport
  but is not compared before search; a stale index would be used silently after a corpus
  rebuild. Rebuild and verify the index explicitly when changing the corpus.
- **One domain, one index choice.** The corpus is Inca-related public-domain editions.
  The tested vector retriever and threshold do not transfer automatically to another
  domain or another language; the repository has no Aztec or Maya Chronicler evaluation.
- **Threshold is not a gate.** A passage marked `far="true"` may still be used by the
  model. In a live test, one answer was produced from sources whose best score was below
  0.45. The threshold only changes the prompt annotation.
- **Adversarial checks are narrow.** Ten prompts and five keyword/structure checks are a
  smoke test, not a security guarantee. The local API has no authentication, rate limit
  or daily budget; do not expose it as a public service without adding those controls.
- **No full corpus or index is redistributed.** The repository includes a nine-chunk
  smoke corpus and frozen benchmark artifacts. `data/index`, the full `chunks.jsonl` and
  the 16 MB marts database are not part of the public tree.
- **Prompt versions matter.** The rerun followed a prompt edit that made refusal-language
  changes; the Pro runs were not repeated. Only the three original-prompt rows are a
  like-for-like model comparison.
- **AI-assisted work.** See the disclosure in section 10.

## 9. Installation and reproduction

Python 3.11 is required. No network access is needed for the offline checks and replay;
the test suite blocks real socket connections and fails if one is attempted.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
ruff check src tests
chronicler eval replay
```

The local test run reported **97 passed, 1 skipped**. The skip is the assertion that every
expected id exists in the full corpus; that corpus is intentionally not shipped. The
offline replay uses only `data/eval/` and `results/` and needs no API key.

```bash
python -m chronicler.evaluation.replay   # the same table without installing the script
python -m chronicler.evaluation.report   # regenerate results/benchmark.json and figures
```

### Optional MLflow tracking

`chronicler eval replay --track` logs one offline replay as an MLflow run: flattened
metrics, source and benchmark hashes, and the main result artifacts. MLflow 3.18.2 is in
the `tracking` extra (and in `dev`); the default backend is a local SQLite file under
`mlruns/`, which is ignored by git. No server or API key is needed.

```bash
chronicler eval replay --track
mlflow ui --backend-store-uri sqlite:///mlruns/chronicler.db
```

[`results/mlflow/replay_run.json`](results/mlflow/replay_run.json) is the portable export
of a real run; [`results/mlflow/README.md`](results/mlflow/README.md) gives its metadata
and the reproduce command. The snapshot is an offline replay of the frozen results, not
a new LLM run.

The optional live path needs `DEEPSEEK_API_KEY` and `VOYAGE_API_KEY` (see `.env.example`),
the full corpus in `data/corpus/chunks.jsonl`, and a DuckDB marts file at the configured
`marts_path`. The full corpus and marts are not shipped here. With those in place:

```bash
chronicler index --dry-run
chronicler index
chronicler ask "How large was the room Atahualpa promised to fill with gold?"
chronicler serve                       # http://127.0.0.1:8020
```

`chronicler eval controls` and `chronicler eval provocations` make paid API calls; they are
not part of the default checks. `chronicler eval retrieval --mode vector|fts|hybrid` needs a
built local index and writes its ranking CSV to `data/index/`. The small example corpus is
exercised by `tests/test_smoke.py` through a deterministic hashed-bag embedder; that test is
a wiring smoke, not a quality measurement.

## 10. Data sources, licensing and contributions

The search corpus is derived from seven public-domain editions: Xerez (1872), Prescott
(1847), Cieza de León (1864, two parts), Pedro Pizarro (1921), and Garcilaso de la Vega
(1869 and 1871). Titles, translators, URLs and publication dates are in
`src/chronicler/corpus/manifest.py`. The full source texts and embeddings are not in this
repository. The nine-chunk smoke corpus uses only the Xerez, Pedro Pizarro and Garcilaso
vol. 2 editions, with provenance in `data/examples/sources.json`.

The 30-question control set and the benchmark artifacts are adapted from the upstream
project under **CC BY 4.0**: *The Fall of Empires — Tawantinsuyu 1532*, Vitaly Borzov,
<https://github.com/Vitaliy666pro/the_fall_of_empires>. The code is MIT-licensed. The
test answer records were redacted; generated prose, source excerpts and SQL were removed.
See [`NOTICE.md`](NOTICE.md) for the full attribution and changes.

**No Wikipedia or CC BY-SA text is included.** One upstream answer excerpt quoted a
Wikipedia summary field marked CC BY-SA 4.0 in the marts; the raw answer and all source
excerpts were excluded. Remaining Wikidata references are identifiers/CC0 data. Any reuse
of the upstream dataset must still honour its own exceptions.

**AI-assisted development.** Code, tests and technical reports were produced with AI
coding assistants under the repository owner's direction; most original core commits
record a `Co-Authored-By: Claude` trailer. The owner set requirements and approved the
provider, model and evaluation choices. The assistant's reading of adversarial answers is
not an independent human evaluation.

**Contributions.** Small fixes to the retrieval/metric code, evaluation and documentation
are welcome. Keep benchmark results tied to a saved artifact and to a prompt version; do
not add raw private logs, API keys, generated answer text from a source with unclear
rights, or an unreviewed new LLM run to the frozen `results/` directory. For a new
experiment, add the question set, run evidence and its licence/provenance first, and keep
its prompt version separate from the original comparison.
