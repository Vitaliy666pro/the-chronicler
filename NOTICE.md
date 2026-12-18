# Provenance, licences and changes

This repository is a compact extraction from
**The Fall of Empires — Tawantinsuyu 1532**, by Vitaly Borzov:
<https://github.com/Vitaliy666pro/the_fall_of_empires> (source commit `8c3e578`).
The code was originally MIT-licensed; the extracted code keeps that licence (see
[`LICENSE`](LICENSE)). The upstream project holds the full board, dataset and corpus;
they are not included here.

## Data and benchmark attribution

`data/eval/chronicler_questions.csv` and the benchmark material in `results/` are
adapted from the upstream `data/eval/` under
[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
Upstream attribution, as written in its data licence:

> The Fall of Empires — Tawantinsuyu 1532, Vitaly Borzov,
> <https://github.com/Vitaliy666pro/the_fall_of_empires>.

Changes made for this repository: four answer runs were redacted to ids, verdicts,
usage, cost, time and other numeric fields; generated answer prose, source excerpts
and SQL text were removed; prompts and internal task identifiers are not copied.
`results/retrieval/fts.csv` was regenerated from the original local index; vector and
hybrid rankings are the upstream saved files. The benchmark JSON and figures are
derived tables from those files.

## Source corpus

The search index was built from seven public-domain editions listed in
`src/chronicler/corpus/manifest.py`: Xerez (1872), Prescott (1847), Cieza de León
parts 1–2 (1864), Pedro Pizarro (1921), and Garcilaso de la Vega volumes 1–2
(1869, 1871). Their publication dates and source URLs are in the manifest. The
editions are public domain in the United States under the publication-date rationale
recorded upstream; this repository does not provide a legal opinion for every
jurisdiction and does not redistribute the full source texts or their embeddings.

The small `data/examples/corpus.jsonl` contains nine chunks from the Xerez, Pedro
Pizarro and Garcilaso vol. 2 editions, with their metadata and `sources.json`
provenance. It is a smoke fixture, not the benchmark corpus. No Project Gutenberg
text is present in the examples. The upstream manifest also names three
Project Gutenberg editions; only that metadata is retained, not their text or
derived chunks. Project Gutenberg's trademark and licence terms are at
<https://www.gutenberg.org/policy/license.html>.

## Wikipedia / Wikimedia

No Wikipedia lead or other CC BY-SA text is included. The upstream marts contained
some Wikipedia summary fields under CC BY-SA 4.0; an upstream answer excerpt quoted
one of them. Those source excerpts and all generated answers were excluded from the
public benchmark records. The remaining dataset references are identifiers and
numbers; Wikidata content is CC0. Any reuse of the upstream data must preserve the
upstream exceptions described in its `data/LICENSE.md`.

## AI-assisted development

The Chronicler code, tests and technical reports were developed with AI coding
assistants under the repository owner's direction. The owner set requirements and
approved the provider, model and evaluation choices. Most upstream core commits
carry a `Co-Authored-By: Claude` trailer. This repository does not claim that the
owner hand-wrote every line, and the assistant's reading of adversarial responses
is not an independent human evaluation.
