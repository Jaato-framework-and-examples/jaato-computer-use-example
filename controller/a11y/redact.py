"""Label redaction: keep sensitive on-screen text away from the model.

``packageScope`` decides WHICH apps the model may see; this decides what text
from an in-scope app it reads. Node labels (text / content-description), window
titles and action acks routinely carry things the task never needs — a
signed-in email, a person's name, an SMS one-time code, a card number, an API
key in a terminal.

Two places that text reaches the model, two owners:

- **Text** (the tree, acks, window titles, fast-path notes) travels as tool
  results and messages through the jaato daemon. With **jaato-premium**'s
  pseudonymization installed, the daemon replaces sensitive values with
  reversible placeholders (``<PERSON_1>``) before the model sees them — with far
  better detection (Presidio + spaCy NER) than any pattern list here, and with
  placeholders swapped back into tool arguments. So in that mode the controller
  leaves text alone.
- **Pixels** of the set-of-marks screenshot are never touched by premium (its
  analyzer is text-only; image bytes are skipped). So the controller blanks the
  nodes whose labels hold something sensitive — deciding with premium's OWN
  analyzer and the same settings (``JAATO_REDACTION_*``, ``redaction.json``), so
  what is hidden in the text is exactly what is hidden in the image.

Without premium the built-in :class:`LabelRedactor` patterns do both jobs:
they rewrite the text (``[redacted:email]``) and pick the nodes to blank.

:func:`build` selects the mode from ``redaction.detector`` (``auto`` |
``premium`` | ``patterns`` | ``off``) and returns an object with the same two
methods either way: ``clean(text)`` (what the controller does to text) and
``redacts(text)`` (whether that node's pixels are blanked).

It runs controller-side and is deliberately NOT part of the wire: the device
already masks password nodes before compression (``redaction.maskPasswordNodes``).
Local matching (the fast path's ``tap <label>``) and the audit trail keep the raw
labels — they never reach the model.

Built-in pattern categories (``redaction.labels``, patterns mode only):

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
import logging
import os
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Pattern, Tuple

log = logging.getLogger("a11y.redact")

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
    """Built-in patterns: replaces secret-looking spans in text with
    ``[redacted:<category>]`` and blanks those nodes' pixels."""

    #: Shown at startup.
    mode = "patterns"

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

    def describe(self) -> str:
        if not self.enabled:
            return "off — on-screen text reaches the model as is"
        return (f"built-in patterns ({', '.join(self.categories)}) — text redacted and "
                "matching screenshot regions blanked. jaato-premium's pseudonymization "
                "is not active, so names and other PII the patterns don't know pass "
                "through")


def _number_sub(m: "re.Match[str]") -> str:
    # Leave an ISO date (2026-12-16) alone; it's 8 digits but not a secret.
    return m.group(0) if _DATE.match(m.group(0)) else "[redacted:number]"


#: A redactor that changes nothing (redaction disabled / tests).
NOOP = LabelRedactor(())


# --- jaato-premium ------------------------------------------------------------

#: Same knob names, same meaning as jaato-premium's pseudonymization
#: (``jaato-scaffold explain pseudonymization``).
ENABLED_ENV = "JAATO_REDACTION_ENABLED"
LANGUAGE_ENV = "JAATO_REDACTION_LANGUAGE"
SPACY_MODEL_ENV = "JAATO_REDACTION_SPACY_MODEL"
ENTITIES_ENV = "JAATO_REDACTION_ENTITIES"
EXCLUDED_ENV = "JAATO_REDACTION_EXCLUDED_ENTITIES"
HELPERS_ENV = "JAATO_REDACTION_HELPERS"
_FALSY = {"false", "0", "no", "off"}


class PremiumDetector:
    """Blanks the screenshot regions jaato-premium would pseudonymise in text.

    ``clean`` is the identity: the daemon pseudonymises text on its way to the
    model (seat 1 for messages, seat 2 for tool results), so rewriting it here
    would only lose premium's reversible placeholders. ``redacts`` asks premium's
    analyzer — built with the session's settings — whether a label holds
    anything it detects. Results are cached per string (labels repeat from
    screen to screen; NER is the cost)."""

    mode = "premium"
    enabled = True

    def __init__(self, analyze: Callable[[str], bool], description: str = "",
                 cache_size: int = 4096) -> None:
        self._analyze = analyze
        self._description = description
        self._cache: Dict[str, bool] = {}
        self._cache_size = cache_size

    def clean(self, text: Optional[str]) -> Optional[str]:
        return text

    def redacts(self, text: Optional[str]) -> bool:
        if not text or not text.strip():
            return False
        hit = self._cache.get(text)
        if hit is None:
            hit = bool(self._analyze(text))
            if len(self._cache) >= self._cache_size:
                self._cache.clear()
            self._cache[text] = hit
        return hit

    def describe(self) -> str:
        return ("jaato-premium pseudonymization — the daemon pseudonymises text; the "
                "controller blanks the screenshot regions premium's analyzer flags"
                + (f" ({self._description})" if self._description else ""))


def _read_dotenv(path: Path) -> Dict[str, str]:
    """Minimal ``KEY=VALUE`` reader (comments, ``export``, quotes)."""
    out: Dict[str, str] = {}
    if not path.is_file():
        return out
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.removeprefix("export ").partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        out[key.strip()] = value
    return out


def session_env(workspace: str, profile_path: Optional[str] = None,
                environ: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """The env a session in ``workspace`` resolves its redaction knobs from, in
    premium's precedence: the profile's ``env:``, then the workspace ``.env``,
    then the process environment (the daemon's, which this controller
    autostarts with its own)."""
    env: Dict[str, str] = dict(os.environ if environ is None else environ)
    env.update(_read_dotenv(Path(workspace) / ".env"))
    if profile_path and Path(profile_path).is_file():
        import yaml
        profile = yaml.safe_load(Path(profile_path).read_text()) or {}
        env.update({str(k): str(v) for k, v in (profile.get("env") or {}).items()})
    return env


def premium_installed() -> bool:
    import importlib.util
    try:
        return importlib.util.find_spec("jaato_premium.pseudonymization") is not None
    except ModuleNotFoundError:
        return False


def build_premium(workspace: str, env: Dict[str, str]) -> PremiumDetector:
    """A :class:`PremiumDetector` using premium's analyzer, configured exactly
    as a session in ``workspace`` would be (language, spaCy model, entity
    allow/deny lists, ``redaction.json``). Raises if it can't be built — the
    caller decides whether that is fatal (it is whenever premium is meant to be
    on: a session would be refused for the same reason)."""
    from jaato_premium.pseudonymization import (EntityFilteredAnalyzer,
                                                analyze_to_spans,
                                                build_default_analyzer, load_helpers)

    def entities(raw: str):
        return frozenset(e.strip().upper() for e in raw.split(",") if e.strip())

    language = env.get(LANGUAGE_ENV, "").strip() or "en"
    model = env.get(SPACY_MODEL_ENV, "").strip() or None
    include_raw = env.get(ENTITIES_ENV, "")
    helpers = load_helpers(workspace, None, env.get(HELPERS_ENV, "").strip() or None)
    analyzer = EntityFilteredAnalyzer(
        build_default_analyzer(language=language, spacy_model=model),
        include=entities(include_raw) if include_raw.strip() else None,
        exclude=entities(env.get(EXCLUDED_ENV, "")),
        helpers=helpers)

    def analyze(text: str) -> bool:
        return bool(analyze_to_spans(analyzer, text, language=language))

    desc = f"language {language}" + (f", model {model}" if model else "")
    if helpers is not None:
        desc += ", with redaction.json"
    return PremiumDetector(analyze, desc)


DETECTORS = ("auto", "premium", "patterns", "off")


def build(detector: str, categories: Iterable[str], workspace: str,
          profile_path: Optional[str] = None,
          environ: Optional[Dict[str, str]] = None,
          premium_factory: Callable[[str, Dict[str, str]], PremiumDetector] = build_premium,
          installed: Callable[[], bool] = premium_installed):
    """Pick the label redaction for this run.

    - ``auto`` (default): premium when ``jaato-premium[pseudonymization]`` is
      installed and ``JAATO_REDACTION_ENABLED`` isn't false — the same decision
      the daemon makes for the session; otherwise the built-in patterns.
    - ``premium``: premium, or fail at startup.
    - ``patterns``: the built-in patterns (``categories``).
    - ``off``: nothing.

    When premium is chosen but its analyzer can't be built (e.g. the spaCy model
    isn't installed), this raises: the daemon would refuse the session for the
    same reason, and quietly blanking nothing would be worse."""
    if detector not in DETECTORS:
        raise ValueError(f"redaction.detector={detector!r}; expected one of {list(DETECTORS)}")
    if detector == "off":
        return NOOP
    if detector == "patterns":
        return LabelRedactor(categories)
    env = session_env(workspace, profile_path, environ)
    enabled = env.get(ENABLED_ENV, "").strip().lower() not in _FALSY
    if detector == "premium":
        if not installed():
            raise RuntimeError("redaction.detector is 'premium' but jaato-premium's "
                               "pseudonymization is not installed "
                               "(pip install 'jaato-premium[pseudonymization]')")
        if not enabled:
            raise RuntimeError(f"redaction.detector is 'premium' but {ENABLED_ENV} turns "
                               "pseudonymization off for this workspace")
        return premium_factory(workspace, env)
    # auto
    if installed() and enabled:
        return premium_factory(workspace, env)
    if installed() and not enabled:
        log.info("jaato-premium installed but %s is off; using built-in patterns", ENABLED_ENV)
    return LabelRedactor(categories)
