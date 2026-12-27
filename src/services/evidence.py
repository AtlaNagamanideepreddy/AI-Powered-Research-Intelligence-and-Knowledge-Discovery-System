# Evidence verification service matching extracted quotes against paper pages and abstracts.

from __future__ import annotations

import difflib
import re
import unicodedata
from collections import Counter
from typing import Optional, Sequence

from src.core.models import (
    Evidence,
    Extraction,
    Field,
    MISSING_FIELD_VALUE,
    Page,
    Paper,
)

FUZZY_THRESHOLD = 0.92
MIN_FUZZY_WORDS = 6

_EXTRACTION_FIELD_NAMES = (
    "objective",
    "method",
    "dataset",
    "metrics",
    "results",
    "limitations",
    "future_work",
)

_LIGATURE_MAP = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\ufb05": "ft",
        "\ufb06": "st",
        "\u00ad": "",
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00a0": " ",
    }
)

_NEGATION_WORDS = frozenset(
    {
        "not",
        "no",
        "never",
        "none",
        "neither",
        "nor",
        "nothing",
        "nowhere",
        "hardly",
        "scarcely",
        "without",
        "cannot",
        "cant",
        "can't",
        "dont",
        "don't",
        "doesnt",
        "doesn't",
        "didnt",
        "didn't",
        "isnt",
        "isn't",
        "arent",
        "aren't",
        "wasnt",
        "wasn't",
        "werent",
        "weren't",
        "wont",
        "won't",
        "wouldnt",
        "wouldn't",
        "shouldnt",
        "shouldn't",
        "couldnt",
        "couldn't",
        "lack",
        "lacks",
        "lacking",
        "fail",
        "fails",
        "failed",
    }
)

_NUMBER_RE = re.compile(r"(?<![a-zA-Z0-9])-?\d+(?:[.,]\d+)?%?")
_WORD_RE = re.compile(r"[a-z0-9']+")


def normalize_for_evidence(text: str) -> str:
    """Normalize Unicode, ligatures, hyphens, case, and whitespace for quote matching."""
    if not text:
        return ""
    cleaned = text.translate(_LIGATURE_MAP)
    cleaned = unicodedata.normalize("NFKC", cleaned)
    # Join words broken across lines or spaces with a hyphen (e.g., "algo-\nrithm" or "algo- rithm").
    cleaned = re.sub(r"([A-Za-z])-\s+([a-z])", r"\1\2", cleaned)
    # Normalize remaining intra-word hyphens to spaces so "open-domain" matches "open domain".
    cleaned = re.sub(r"(?<=[A-Za-z0-9])-(?=[A-Za-z0-9])", " ", cleaned)
    cleaned = cleaned.casefold()
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _extract_numbers(norm_text: str) -> Counter[str]:
    return Counter(_NUMBER_RE.findall(norm_text))


def _extract_negations(norm_text: str) -> Counter[str]:
    tokens = _WORD_RE.findall(norm_text)
    return Counter(tok for tok in tokens if tok in _NEGATION_WORDS)


def _critical_tokens_match(norm_quote: str, norm_window: str) -> bool:
    """Require all numbers and negation words in the quote to match the candidate window."""
    quote_nums = _extract_numbers(norm_quote)
    window_nums = _extract_numbers(norm_window)
    for num, count in quote_nums.items():
        if window_nums.get(num, 0) < count:
            return False

    quote_negs = _extract_negations(norm_quote)
    window_negs = _extract_negations(norm_window)
    return quote_negs == window_negs


def _matches_text(norm_quote: str, norm_target: str) -> bool:
    """Check exact substring match first, then fuzzy SequenceMatcher (>= 0.92, >= 6 words)."""
    if not norm_quote or not norm_target:
        return False

    if norm_quote in norm_target:
        return True

    quote_words = norm_quote.split()
    if len(quote_words) < MIN_FUZZY_WORDS:
        return False

    target_words = norm_target.split()
    if len(target_words) < MIN_FUZZY_WORDS:
        return False

    q_len = len(quote_words)
    min_win = max(MIN_FUZZY_WORDS, q_len - 2)
    max_win = min(len(target_words), q_len + 2)

    for win_len in range(min_win, max_win + 1):
        if win_len > len(target_words):
            continue
        for start in range(0, len(target_words) - win_len + 1):
            window_text = " ".join(target_words[start : start + win_len])
            if not _critical_tokens_match(norm_quote, window_text):
                continue
            ratio = difflib.SequenceMatcher(None, norm_quote, window_text).ratio()
            if ratio >= FUZZY_THRESHOLD:
                return True

    return False


def verify_quote(
    evidence: Evidence,
    *,
    pages: Sequence[Page],
    abstract: Optional[str] = None,
) -> Evidence:
    """Verify one Evidence quote against paper pages or abstract, correcting page if needed."""
    norm_quote = normalize_for_evidence(evidence.quote)
    if not norm_quote:
        return evidence.model_copy(update={"verified": False, "page": None, "source_label": None})

    norm_pages = {
        p.page: normalize_for_evidence(p.text)
        for p in sorted(pages, key=lambda item: item.page)
        if p.text
    }

    # 1. Try stated page first (exact, then fuzzy).
    if evidence.page is not None and evidence.page in norm_pages:
        if _matches_text(norm_quote, norm_pages[evidence.page]):
            return evidence.model_copy(
                update={
                    "verified": True,
                    "page": evidence.page,
                    "source_label": f"page {evidence.page}",
                }
            )

    # 2. Search all other pages (exact first across all pages, then fuzzy).
    for page_num, norm_text in norm_pages.items():
        if page_num == evidence.page:
            continue
        if norm_quote in norm_text:
            return evidence.model_copy(
                update={
                    "verified": True,
                    "page": page_num,
                    "source_label": f"page {page_num}",
                }
            )

    for page_num, norm_text in norm_pages.items():
        if page_num == evidence.page:
            continue
        if _matches_text(norm_quote, norm_text):
            return evidence.model_copy(
                update={
                    "verified": True,
                    "page": page_num,
                    "source_label": f"page {page_num}",
                }
            )

    # 3. Check abstract if available; label abstract evidence "abstract".
    norm_abstract = normalize_for_evidence(abstract or "")
    if norm_abstract and _matches_text(norm_quote, norm_abstract):
        return evidence.model_copy(
            update={
                "verified": True,
                "page": None,
                "source_label": "abstract",
            }
        )

    # 4. Not found anywhere -> unverified and page=None.
    return evidence.model_copy(update={"verified": False, "page": None, "source_label": None})


def verify_extraction(
    extraction: Extraction,
    *,
    pages: Sequence[Page],
    paper: Optional[Paper] = None,
) -> Extraction:
    """Verify every quote in an Extraction and mark fields with no verified quote as unverified."""
    abstract = paper.abstract if paper is not None else None
    updated_fields: dict[str, Field] = {}

    for field_name in _EXTRACTION_FIELD_NAMES:
        field_obj: Field = getattr(extraction, field_name)
        verified_evidence = [
            verify_quote(ev, pages=pages, abstract=abstract)
            for ev in field_obj.evidence
        ]
        has_verified = any(ev.verified for ev in verified_evidence)
        is_missing = field_obj.value.strip().lower() == MISSING_FIELD_VALUE.lower()
        is_unverified = (not is_missing) and (not has_verified)
        updated_fields[field_name] = field_obj.model_copy(
            update={
                "evidence": verified_evidence,
                "unverified": is_unverified,
            }
        )

    return extraction.model_copy(update=updated_fields)
