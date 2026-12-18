# Smoke-test corpus

`corpus.jsonl` holds nine chunks (about 15 KB) copied from the original 4,532-chunk
corpus. They cover the ransom-room question and the Hiram Bingham no-answer question;
they exist to test the retrieval/tool/citation path offline, not to reproduce the
benchmark or measure quality.

`mini_marts.sql` is a two-table DuckDB fixture for the same smoke test. It is synthetic
test data, not a historical estimate: `events` has one dated place and `narrative` is a
hidden table used to verify the SQL wall.

The three source editions are listed in `sources.json`:

- Francisco de Xerez, *Reports on the Discovery of Peru*, tr. Clements R. Markham (1872),
  Internet Archive copy;
- Pedro Pizarro, *Relation of the Discovery and Conquest of the Kingdoms of Peru*,
  tr. Philip Ainsworth Means (1921), Internet Archive OCR;
- Inca Garcilaso de la Vega, *First Part of the Royal Commentaries of the Yncas*,
  vol. 2, tr. Clements R. Markham (1871), Internet Archive OCR.

The editions are old enough to be public domain in the United States; the repository
does not make a legal claim for every jurisdiction. The excerpts are unmodified apart
from the chunking already present upstream; spelling and OCR errors are retained.
No Wikipedia or other CC BY-SA text is included here.
