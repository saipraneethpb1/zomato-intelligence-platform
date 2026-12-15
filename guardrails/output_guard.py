"""Output guardrail: PII masking (email, 10-digit phone, 16-digit card) and URL allow-listing."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse

ALLOWED_DOMAINS = frozenset(
    {
        "help.zomato-demo.internal",
        "support.zomato-demo.internal",
    }
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_CARD_RE = re.compile(r"(?<!\d)(?:\d{4}[-\s]?){3}\d{4}(?!\d)")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+91[-\s]?)?[6-9]\d{9}(?!\d)|(?<!\d)\d{10}(?!\d)")
_URL_RE = re.compile(r"https?://[^\s<>\"')]+", re.I)


def sanitize_output(text: str) -> dict[str, Any]:
    """Mask PII and strip non-allow-listed URLs from assistant responses."""
    actions: list[str] = []
    out = text

    # 1. Strip links outside ALLOWED_DOMAINS
    def _replace_url(match: re.Match[str]) -> str:
        url = match.group(0)
        trailing = ""
        while url and url[-1] in ".,;:!?)":
            trailing = url[-1] + trailing
            url = url[:-1]
        host = (urlparse(url).hostname or "").lower()
        if host in ALLOWED_DOMAINS:
            return url + trailing
        actions.append(f"removed_link:{host or 'unknown'}")
        return "[REMOVED_LINK]" + trailing

    out = _URL_RE.sub(_replace_url, out)

    # 2. Mask email addresses
    if _EMAIL_RE.search(out):
        actions.append("masked_email")
        out = _EMAIL_RE.sub("[REDACTED_EMAIL]", out)

    # 3. Mask 16-digit card-like numbers BEFORE 10-digit phones so 16 digits are not partially matched
    if _CARD_RE.search(out):
        actions.append("masked_card")
        out = _CARD_RE.sub("[REDACTED_CARD]", out)

    # 4. Mask 10-digit mobile numbers
    if _PHONE_RE.search(out):
        actions.append("masked_phone")
        out = _PHONE_RE.sub("[REDACTED_PHONE]", out)

    return {
        "text": out,
        "modified": out != text,
        "actions": actions,
    }
