"""The chat corpus of D18: public-domain sources and their chunked text.

The package keeps the corpus separate from the curated dataset: ``data/curated`` is
the auditable dataset of numbers, while ``data/corpus`` is the text the chat of D19
searches. The sources are declared in :mod:`chronicler.corpus.manifest`, the text is split
in :mod:`chronicler.corpus.chunk`, and :mod:`chronicler.corpus.build` writes the local artifacts.
"""

from chronicler.corpus.build import run

__all__ = ["run"]
