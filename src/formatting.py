"""Telegram HTML sanitization and safe message splitting utilities."""

from __future__ import annotations

import re

_CODE_FENCE_RE = re.compile(r"^\s*```(?:html)?\s*\n?(.*?)\n?```\s*$", re.DOTALL | re.IGNORECASE)
_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_LI_OPEN_RE = re.compile(r"<li\b[^>]*>", re.IGNORECASE)
_LI_CLOSE_RE = re.compile(r"</li>", re.IGNORECASE)
_BLOCK_CLOSE_RE = re.compile(r"</(?:p|div|h[1-6]|ul|ol)>|<hr\s*/?>", re.IGNORECASE)
_UNSUPPORTED_OPEN_RE = re.compile(
    r"<(?:p|div|span|ul|ol|h[1-6])\b[^>]*>|</span>", re.IGNORECASE
)
_ALL_TAGS_RE = re.compile(r"</?[a-zA-Z][^>]*>")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def sanitize_telegram_html(text: str) -> str:
    """Clean Gemini output into Telegram-compatible HTML."""
    cleaned = text.strip()
    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    cleaned = _BR_RE.sub("\n", cleaned)
    cleaned = _LI_OPEN_RE.sub("• ", cleaned)
    cleaned = _LI_CLOSE_RE.sub("\n", cleaned)
    cleaned = _BLOCK_CLOSE_RE.sub("\n", cleaned)
    cleaned = _UNSUPPORTED_OPEN_RE.sub("", cleaned)
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def strip_html_tags(text: str) -> str:
    """Remove HTML tags for plain-text fallback delivery."""
    stripped = _ALL_TAGS_RE.sub("", text)
    stripped = _MULTI_NEWLINE_RE.sub("\n\n", stripped)
    return stripped.strip()


def split_telegram_message(text: str, max_len: int = 4000) -> list[str]:
    """Split a long message into chunks not exceeding max_len characters."""
    if max_len <= 0:
        raise ValueError("max_len must be positive")

    remaining = text.strip()
    if not remaining:
        return []

    chunks: list[str] = []
    while len(remaining) > max_len:
        window = remaining[:max_len]
        split_at = -1
        for sep in ("\n\n", "\n", " "):
            idx = window.rfind(sep)
            if idx > 0:
                split_at = idx
                break

        if split_at == -1:
            split_at = max_len

        chunk = remaining[:split_at].strip()
        if chunk:
            chunks.append(chunk)
        remaining = remaining[split_at:].strip()

    if remaining:
        chunks.append(remaining)
    return chunks
