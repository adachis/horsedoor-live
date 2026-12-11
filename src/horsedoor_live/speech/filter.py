"""Shared caption filtering and pipeline routing."""

from __future__ import annotations

import logging
import re
from typing import Callable

from ..privacy_gate import LiveGate

logger = logging.getLogger("horsedoor_live.captions")

_WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)*", re.UNICODE)


def is_punctuation_only(text: str) -> bool:
    """Return True if text has no alphanumeric characters."""
    return not any(ch.isalnum() for ch in text)


def has_repeated_phrase_loop(text: str, min_words: int = 3, min_repeats: int = 3) -> bool:
    """Return True if any phrase of >= min_words words appears >= min_repeats times non-overlapping."""
    words = _WORD_RE.findall(text.lower())
    total = len(words)
    if total < min_words * min_repeats:
        return False

    max_phrase_len = total // min_repeats
    for phrase_len in range(min_words, max_phrase_len + 1):
        seen: dict[tuple[str, ...], tuple[int, int]] = {}
        for idx in range(0, total - phrase_len + 1):
            phrase = tuple(words[idx : idx + phrase_len])
            count, last_end = seen.get(phrase, (0, -1))
            if idx >= last_end:
                count += 1
                if count >= min_repeats:
                    return True
                seen[phrase] = (count, idx + phrase_len)
    return False


class CaptionFilter:
    """Filters empty, punctuation-only, and looped-phrase captions."""

    def filter_interim(self, text: str) -> str | None:
        cleaned = text.strip()
        if not cleaned or is_punctuation_only(cleaned):
            return None
        return cleaned

    def filter_final(self, text: str) -> str | None:
        cleaned = text.strip()
        if not cleaned:
            return None
        if is_punctuation_only(cleaned):
            return None
        if has_repeated_phrase_loop(cleaned):
            return None
        return cleaned


class CaptionPipeline:
    """Shared pipeline that filters engine captions and emits them only while live."""

    def __init__(
        self,
        gate: LiveGate,
        emit_interim: Callable[[int, str], None],
        emit_final: Callable[[int, str], None],
        caption_filter: CaptionFilter | None = None,
    ) -> None:
        self._gate = gate
        self._emit_interim = emit_interim
        self._emit_final = emit_final
        self._filter = caption_filter or CaptionFilter()

        self.interims_sent = 0
        self.finals_sent = 0
        self.finals_dropped = 0

    def handle_interim(self, utterance_id: int, text: str) -> bool:
        if not self._gate.is_live:
            return False
        cleaned = self._filter.filter_interim(text)
        if cleaned is None:
            return False
        self._emit_interim(utterance_id, cleaned)
        self.interims_sent += 1
        return True

    def handle_final(self, utterance_id: int, text: str) -> bool:
        if not self._gate.is_live:
            return False
        cleaned = self._filter.filter_final(text)
        if cleaned is None:
            self.finals_dropped += 1
            logger.info("Dropped filtered final caption (dropped=%d)", self.finals_dropped)
            return False
        self._emit_final(utterance_id, cleaned)
        self.finals_sent += 1
        return True
