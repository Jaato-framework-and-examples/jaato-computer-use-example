"""Label redaction: keep secret-looking text in on-screen labels away from the model.

``packageScope`` decides WHICH apps the model may see; this decides what text from
an in-scope app it reads. Node labels (text / content-description), window titles
and action acks routinely carry things the task never needs — a signed-in email,
an SMS one-time code in a notification row, a card or phone number, an API key in
a terminal — and the model has no use for them that outweighs sending them to a
model provider and its logs.

The filter is **pattern-based and conservative**: it replaces only the matching
span (``"Signed in as bob@x.com"`` -> ``"Signed in as [redacted:email]"``), so the
control stays visible and nameable to the model. It is applied at every place a
label leaves the controller for the model — the tree text, the set-of-marks image
(the redacted node's pixels are blanked), acks, window titles and fast-path notes.

It runs controller-side and is deliberately NOT part of the wire: the device
already masks password nodes before compression (``redaction.maskPasswordNodes``);
this is policy over what the *mind* forwards, so it lives with the mind. Local
matching (the fast path's ``tap <label>``) and the audit trail keep the raw
labels — they never reach the model.

Categories (``redaction.labels`` in ``a11y-bridge.yaml``):

- ``secret`` — well-known credential prefixes (``sk-``, ``ghp_``, ``xoxb-``,
  ``AKIA``, ``Bearer …``) and long opaque tokens mixing letters and digits.
- ``email`` — email addresses.
- ``number`` — runs of 6+ digits (optionally space/dash separated): one-time
  codes, phone, card and account numbers. ISO dates and times are left alone.
- ``url`` — ``http(s)://…`` / ``www.…`` links. Off by default: browser tasks often
  need the address bar.
"""
from __future__ import annotations

import re
from typing import Iterable, List, Optional, Pattern, Tuple

#: Categories enabled when the config doesn't say.
DEFAULT_CATEGORIES = ("secret", "email", "number")
ALL_CATEGORIES = ("secret", "email", "number", "url")

_SECRET = re.compile(
    r"(?:"
    r"\b(?:sk|pk|rk)-[A-Za-z0-9_-]{8,}"                  # sk-..., pk-...
    r"|\bgh[pousr]_[A-Za-z0-9]{16,}"                     # GitHub tokens
    r"|\bxox[abprs]-[A-Za-z0-9-]{8,}"                    # Slack tokens
    r"|\bAKIA[0-9A-Z]{16}\b"                             # AWS access key id
    r"|\bbearer\s+[A-Za-z0-9._~+/=-]{8,}"                # Authorization: Bearer x
    r"|\b(?=[A-Za-z0-9_-]*[A-Za-z])(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{24,}\b"  # opaque token
    r")",
    re.IGNORECASE)
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
# 6+ digits, each optionally followed by ONE space or dash: "123456", "123 456",
# "4111-1111-1111-1111", "+1 555 010 9999" (the + stays, harmlessly).
_NUMBER = re.compile(r"(?<![\w])\d(?:[ -]?\d){5,}(?![\w])")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_URL = re.compile(r"\b(?:https?://|www\.)[^\s]+", re.IGNORECASE)

_PATTERNS = {"secret": _SECRET, "email": _EMAIL, "number": _NUMBER, "url": _URL}
# Order matters: an email or URL can contain digit runs / token-like spans, so
# redact the more specific shapes first.
_ORDER = ("url", "email", "secret", "number")


class LabelRedactor:
    """Replaces secret-looking spans in text with ``[redacted:<category>]``."""

    def __init__(self, categories: Iterable[str] = DEFAULT_CATEGORIES) -> None:
        cats = list(categories)
        bad = [c for c in cats if c not in _PATTERNS]
        if bad:
            raise ValueError(f"unknown label-redaction categories {bad}; "
                             f"expected some of {list(ALL_CATEGORIES)}")
        self.categories = tuple(c for c in _ORDER if c in cats)
        self._patterns: List[Tuple[str, Pattern[str]]] = [
            (c, _PATTERNS[c]) for c in self.categories]

    @property
    def enabled(self) -> bool:
        return bool(self._patterns)

    def clean(self, text: Optional[str]) -> Optional[str]:
        """``text`` with every match replaced; ``None``/empty pass through."""
        if not text or not self._patterns:
            return text
        out = text
        for cat, pat in self._patterns:
            if cat == "number":
                out = pat.sub(_number_sub, out)
            else:
                out = pat.sub(f"[redacted:{cat}]", out)
        return out

    def redacts(self, text: Optional[str]) -> bool:
        """True if :meth:`clean` would change ``text``."""
        return bool(text) and self.clean(text) != text


def _number_sub(m: "re.Match[str]") -> str:
    # Leave an ISO date (2026-12-16) alone; it's 8 digits but not a secret.
    return m.group(0) if _DATE.match(m.group(0)) else "[redacted:number]"


#: A redactor that changes nothing (redaction disabled / tests).
NOOP = LabelRedactor(())
