"""Silent-token cognitive gating and bounded utterance ASR cache for full-duplex Omni backends."""

from __future__ import annotations

from collections import OrderedDict

SILENT_TOKENS: frozenset[str] = frozenset(
    {
        "<|silent|>",
        "<|listen|>",
        "<|noop|>",
        "[silent]",
        "[listen]",
    }
)

_RESPOND_BOUNDARY_TAGS: tuple[str, ...] = ("<|respond|>", "</|respond|>")


def strip_duplex_control_tags(text: str) -> str:
    """Strip outer full-duplex response boundary tags (e.g. `<|respond|>`) without altering body."""
    cleaned = (text or "").strip()
    changed = True
    while changed and cleaned:
        changed = False
        low = cleaned.lower()
        for tag in _RESPOND_BOUNDARY_TAGS:
            if low.startswith(tag):
                cleaned = cleaned[len(tag) :].strip()
                low = cleaned.lower()
                changed = True
            if low.endswith(tag):
                cleaned = cleaned[: -len(tag)].strip()
                low = cleaned.lower()
                changed = True
    return cleaned


def is_silent_output(text: str) -> bool:
    """Return True when a duplex model intentionally suppresses output (cognitive gate)."""
    normalized = strip_duplex_control_tags(text).lower()
    if not normalized:
        return True
    return normalized in SILENT_TOKENS


class UtteranceCache:
    """Bounded `(session_id, revision, utterance_id) -> asr_text` cache.

    Step 1 of a spoken continuous-mode task uploads audio and stores the decoded
    transcript. Step 2+ visual follow-up turns reuse the cached transcript without
    re-uploading the original audio clip. Any new revision, goal cancel, or disconnect
    immediately clears all entries for that session.
    """

    def __init__(self, max_entries: int = 64) -> None:
        self._max_entries = max(4, max_entries)
        self._items: OrderedDict[tuple[str, int, str], str] = OrderedDict()

    def get(self, session_id: str, revision: int, utterance_id: str) -> str | None:
        if not utterance_id:
            return None
        key = (session_id, revision, utterance_id)
        val = self._items.get(key)
        if val is not None:
            self._items.move_to_end(key)
        return val

    def put(self, session_id: str, revision: int, utterance_id: str, text: str) -> None:
        cleaned = text.strip()
        if not utterance_id or not cleaned:
            return
        key = (session_id, revision, utterance_id)
        self._items[key] = cleaned
        self._items.move_to_end(key)
        while len(self._items) > self._max_entries:
            self._items.popitem(last=False)

    def invalidate_session(self, session_id: str) -> int:
        to_delete = [key for key in self._items if key[0] == session_id]
        for key in to_delete:
            del self._items[key]
        return len(to_delete)

    def __len__(self) -> int:
        return len(self._items)
