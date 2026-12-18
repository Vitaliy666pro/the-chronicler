"""The system prompt of The Chronicler and who speaks in each source.

The prompt opens every request, before the tool definitions, so it is the cached
prefix; it must therefore come out byte for byte the same on every call: no date, no
counter, the sources in a fixed order. The voices are kept here as data, not only as
prose in the prompt, because the answer hands them to the reader with each citation.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from chronicler.corpus.manifest import SOURCES

PROMPT_FILE = Path(__file__).with_name("prompt.md")

# Who speaks in each searchable source. The years are of the writing, not of the English
# edition in the corpus: Xerez wrote in 1534, his translation is of 1872.
VOICES: dict[str, str] = {
    "xerez_1872_markham": "Spanish eyewitness: Francisco de Xerez, secretary of Pizarro, "
                          "report of 1534 (with other early reports, tr. Markham 1872)",
    "pedro_pizarro_1921_relation": "Spanish eyewitness: Pedro Pizarro, a page and cousin of "
                                   "Francisco Pizarro, at Cajamarca in 1532; wrote in 1571",
    "cieza_1864_travels_part1": "Spanish chronicler: Pedro de Cieza de Leon, in Peru from "
                                "1547, wrote 1550s from what Spaniards and Andeans told him",
    "cieza_1864_travels_part2": "Spanish chronicler: Pedro de Cieza de Leon, in Peru from "
                                "1547, wrote 1550s from what Spaniards and Andeans told him",
    "garcilaso_1869_royal_commentaries_vol1": "Andean and Spanish: Inca Garcilaso de la Vega, "
                                              "son of an Inca princess and a conquistador, "
                                              "wrote in Spain in 1609 from his Inca kin",
    "garcilaso_1871_royal_commentaries_vol2": "Andean and Spanish: Inca Garcilaso de la Vega, "
                                              "son of an Inca princess and a conquistador, "
                                              "wrote in Spain in 1609 from his Inca kin",
    "prescott_1847_history_conquest_peru": "Historian of the 19th century: William H. "
                                           "Prescott, 1847, from Spanish documents; not a "
                                           "witness",
}


def voice(corpus_id: str) -> str:
    """Who speaks in a source; an unknown source is said to be unknown, not guessed."""
    return VOICES.get(corpus_id, "source of unknown kind")


@lru_cache(maxsize=1)
def system_prompt() -> str:
    """The prompt with the list of the searchable sources, in the order of the manifest."""
    lines = [f"- `{source.corpus_id}` - {source.title}. {voice(source.corpus_id)}."
             for source in SOURCES if source.include_in_chunks]
    return PROMPT_FILE.read_text(encoding="utf-8").replace("{sources}", "\n".join(lines))
