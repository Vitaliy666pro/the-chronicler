"""The list of public-domain sources that feed the chat corpus.

Every source carries the same fields, including the licence and why it is in the
corpus. The list is a plain Python constant, not a CSV under ``data/curated``:
the corpus is an input to the retrieval index, not part of the audited dataset.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from chronicler.types import Slug

CORPUS_ROOT = Path(__file__).resolve().parents[3] / "data" / "corpus"
RAW_DIR = CORPUS_ROOT / "raw"
REFERENCE_DIR = CORPUS_ROOT / "reference"
CHUNKS_FILE = CORPUS_ROOT / "chunks.jsonl"
MANIFEST_FILE = CORPUS_ROOT / "manifest.json"

SourceKind = Literal["project_gutenberg", "archive_org", "local", "eada_reference"]
Language = Literal["en", "es"]
LicenceKind = Literal["public_domain", "free_with_header"]


class CorpusSource(BaseModel):
    """One text of the corpus and the facts needed to cite and process it."""

    model_config = ConfigDict(extra="forbid")

    corpus_id: Slug
    title: str
    author: str
    translator: str | None = None
    year: int = Field(ge=1400, le=2026)
    language: Language
    source_kind: SourceKind
    source_url: str
    source_id: str | None = None
    raw_file: str
    licence_kind: LicenceKind
    licence_name: str
    licence_url: str | None = None
    include_in_chunks: bool = True
    notes: str = ""

    @field_validator("raw_file")
    @classmethod
    def no_parent_directories(cls, raw_file: str) -> str:
        """The raw file is one name inside ``data/corpus/raw`` or ``reference``."""
        if raw_file.startswith(("/", "..")) or "/" in raw_file:
            raise ValueError("raw_file must be a file name inside the corpus directories")
        return raw_file

    def raw_path(self) -> Path:
        """Where the raw text or reference page is stored."""
        root = RAW_DIR if self.source_kind != "eada_reference" else REFERENCE_DIR
        return root / self.raw_file


_ALL_SOURCES: tuple[CorpusSource, ...] = (
    CorpusSource(
        corpus_id="xerez_1872_markham",
        title="Reports on the Discovery of Peru",
        author="Francisco de Xerez",
        translator="Clements R. Markham",
        year=1872,
        language="en",
        source_kind="local",
        source_url="https://archive.org/details/reportsondiscove00markrich",
        source_id="reportsondiscove00markrich",
        raw_file="xerez_1872_markham.txt",
        licence_kind="public_domain",
        licence_name="Public domain (published 1872)",
        notes="Copied from the local source copy already used for the ransom and march data.",
    ),
    CorpusSource(
        corpus_id="prescott_1847_history_conquest_peru",
        title="History of the Conquest of Peru, with a Preliminary View of the "
              "Civilization of the Incas",
        author="William Hickling Prescott",
        year=1847,
        language="en",
        source_kind="project_gutenberg",
        source_url="https://www.gutenberg.org/ebooks/1323",
        source_id="1323",
        raw_file="prescott_1847_history_conquest_peru.txt",
        licence_kind="public_domain",
        licence_name="Project Gutenberg License",
        licence_url="https://www.gutenberg.org/policy/license.html",
        notes="Project Gutenberg text; the edition used by the plan is Prescott 1847.",
    ),
    CorpusSource(
        corpus_id="cieza_1864_travels_part1",
        title="The Travels of Pedro de Cieza de Leon, A.D. 1532-50, Part 1",
        author="Pedro de Cieza de Leon",
        translator="Clements R. Markham",
        year=1864,
        language="en",
        source_kind="project_gutenberg",
        source_url="https://www.gutenberg.org/ebooks/48770",
        source_id="48770",
        raw_file="cieza_1864_travels_part1.txt",
        licence_kind="public_domain",
        licence_name="Project Gutenberg License",
        licence_url="https://www.gutenberg.org/policy/license.html",
    ),
    CorpusSource(
        corpus_id="cieza_1864_travels_part2",
        title="The Travels of Pedro de Cieza de Leon, A.D. 1532-50, Part 2",
        author="Pedro de Cieza de Leon",
        translator="Clements R. Markham",
        year=1864,
        language="en",
        source_kind="project_gutenberg",
        source_url="https://www.gutenberg.org/ebooks/48785",
        source_id="48785",
        raw_file="cieza_1864_travels_part2.txt",
        licence_kind="public_domain",
        licence_name="Project Gutenberg License",
        licence_url="https://www.gutenberg.org/policy/license.html",
    ),
    CorpusSource(
        corpus_id="pedro_pizarro_1921_relation",
        title="Relation of the Discovery and Conquest of the Kingdoms of Peru",
        author="Pedro Pizarro",
        translator="Philip Ainsworth Means",
        year=1921,
        language="en",
        source_kind="archive_org",
        source_url="https://archive.org/details/relationofdiscov0001pedr",
        source_id="relationofdiscov0001pedr",
        raw_file="pedro_pizarro_1921_relation.txt",
        licence_kind="public_domain",
        licence_name="Public domain (published 1921)",
        notes="Archive.org OCR of the 1921 Cortes Society edition; OCR quality is uneven.",
    ),
    CorpusSource(
        corpus_id="garcilaso_1869_royal_commentaries_vol1",
        title="First Part of the Royal Commentaries of the Yncas, Volume 1",
        author="Garcilaso de la Vega",
        translator="Clements R. Markham",
        year=1869,
        language="en",
        source_kind="archive_org",
        source_url="https://archive.org/details/firstpartofroyal01vega",
        source_id="firstpartofroyal01vega",
        raw_file="garcilaso_1869_royal_commentaries_vol1.txt",
        licence_kind="public_domain",
        licence_name="Public domain (published 1869)",
        notes="The Getty scan, companion of volume 2 (D19). The Google scan used until D19, "
              "firstpartroyalc01markgoog, is volume II under a volume I label.",
    ),
    CorpusSource(
        corpus_id="garcilaso_1871_royal_commentaries_vol2",
        title="First Part of the Royal Commentaries of the Yncas, Volume 2",
        author="Garcilaso de la Vega",
        translator="Clements R. Markham",
        year=1871,
        language="en",
        source_kind="archive_org",
        source_url="https://archive.org/details/firstpartofroyal02vega",
        source_id="firstpartofroyal02vega",
        raw_file="garcilaso_1871_royal_commentaries_vol2.txt",
        licence_kind="public_domain",
        licence_name="Public domain (published 1871)",
    ),
    CorpusSource(
        corpus_id="guaman_poma_1615_nueva_coronica",
        title="El primer nueva coronica y buen gobierno",
        author="Felipe Guaman Poma de Ayala",
        year=1615,
        language="es",
        source_kind="archive_org",
        source_url="https://archive.org/details/primer-nueva-coronica-y-buen-gobierno-manuscrito",
        source_id="primer-nueva-coronica-y-buen-gobierno-manuscrito",
        raw_file="guaman_poma_1615_nueva_coronica_manuscript.txt",
        licence_kind="public_domain",
        licence_name="Public domain (manuscript completed 1615)",
        include_in_chunks=False,
        notes="Archive.org OCR of the Royal Danish Library manuscript. The OCR of the "
              "handwriting is not text in any language (D19: 416 of 416 chunks unreadable), "
              "so it stays out of the chunks until a transcription with a checked licence "
              "is found.",
    ),
    CorpusSource(
        corpus_id="titu_cusi_1570_instruccion",
        title="Instruccion del Inca Don Diego de Castro Titu Cusi Yupanqui",
        author="Titu Cusi Yupanqui",
        year=1570,
        language="es",
        source_kind="eada_reference",
        source_url="http://eada.lib.umd.edu/text-entries/instruccion-del-inca-don-diego-de-castro-titu-cusi-yupanqui-al-licenciado-don-lope-garcia-de-castro/",
        raw_file="titu_cusi_1570_instruccion_eada_2002.html",
        licence_kind="free_with_header",
        licence_name="Early Americas Digital Archive, free with retained header",
        include_in_chunks=False,
        notes="The 1570 Spanish original is public domain, but the EADA electronic "
              "transcription is distributed with a 2002 header and is not marked public "
              "domain. Kept as reference only; a PD transcription of the 1916 Urteaga "
              "edition should replace it before it enters the index.",
    ),
)

# Only the seven editions that were included in the published index are searchable.
# The upstream project also lists excluded references (unreadable OCR and an EADA
# transcription without a clear public-domain status); those are not part of this package.
SOURCES = tuple(source for source in _ALL_SOURCES if source.include_in_chunks)
