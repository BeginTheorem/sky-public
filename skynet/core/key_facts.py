"""Key-fact extraction and contradiction check shared by memory verifiers.

Both ``MemoryTransitionVerifier`` (store) and ``SourceAttributionVerifier``
compare an original statement with a candidate by its ISO dates, numbers and
proper nouns; one implementation keeps their verdicts identical.
"""

from __future__ import annotations

import re

DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
NUMBER = re.compile(r"(?<!\d-)\b\d+(?:\.\d+)?(?=[A-Za-z]?\b)(?!-\d)")
PROPER = re.compile(r"\b[A-Z][a-zA-Z]+\b")
GENERIC_ENTITY_SUFFIXES = frozenset({"Corp", "Inc", "Ltd", "LLC", "Co", "Company", "Corporation"})
PROPER_STOPWORDS = frozenset({
    "The", "This", "That", "These", "Those", "A", "An", "It", "He", "She",
    "They", "We", "I", "My", "Our", "Your", "His", "Her", "Its",
})

_DATE_TOKEN = re.compile(r"\d{4}-\d{2}-\d{2}")
_NUMBER_TOKEN = re.compile(r"\d+(?:\.\d+)?")


def key_facts(text: str) -> set[str]:
    date_tokens = set()
    for token in DATE.findall(text):
        date_tokens.update(token.split("-"))
    proper = {
        token
        for token in PROPER.findall(text)
        if token not in date_tokens
        and token not in GENERIC_ENTITY_SUFFIXES
        and token not in PROPER_STOPWORDS
    }
    return set(DATE.findall(text)) | set(NUMBER.findall(text)) | proper


def contradicts(old: set[str], new: set[str]) -> bool:
    old_dates = {token for token in old if _DATE_TOKEN.fullmatch(token)}
    new_dates = {token for token in new if _DATE_TOKEN.fullmatch(token)}
    old_nums = {token for token in old if _NUMBER_TOKEN.fullmatch(token) and "-" not in token}
    new_nums = {token for token in new if _NUMBER_TOKEN.fullmatch(token) and "-" not in token}
    if old_dates and new_dates and not (old_dates & new_dates):
        return True
    if old_nums and new_nums and not (old_nums & new_nums):
        return True
    old_proper = old - old_dates - old_nums
    new_proper = new - new_dates - new_nums
    return bool(old_proper and new_proper and not (old_proper & new_proper))
