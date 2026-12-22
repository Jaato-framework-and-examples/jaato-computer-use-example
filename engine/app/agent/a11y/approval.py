"""Human approval for risky model actions.

The model holds full authority over the device, and a page or message on screen
can steer it (prompt injection) as easily as the operator can. ``packageScope``
bounds *where* it may act; this bounds *what* it may do unattended: an action
that looks irreversible or outward-facing — sending, paying, deleting, signing
out, granting a permission — pauses until the operator says yes in the console.

Two halves:

- :class:`RiskPolicy` (pure) decides whether a model action needs approval and
  says why, from the target node's label (and its children's), the action kind
  and what else is on screen. Modes: ``risky`` (default), ``all`` (every action
  that changes the device), ``off``.
- :class:`ApprovalBroker` asks the operator and waits for the answer: ``y`` allows
  this one action once; ``n``, a timeout, quitting, or no console (``--once``)
  refuses it. Any other text refuses it and is passed to the model as the
  operator's feedback.

Rules that make it hold:

- Only the operator's console answers. Nothing the model sends (tool args, text)
  can mark an action approved, and the approval is for one action only.
- The approval is bound to the exact snapshot the operator was shown. If the
  screen moved while the question was open, the device rejects the act as STALE
  and the controller does NOT re-resolve it against the new screen (the
  ordinary STALE retry is disabled for reviewed actions); the model must look
  again and ask again.
- Unknown targets are reviewed like risky ones (a raw-coordinate tap on nothing
  identifiable, Enter with nothing focused).
- The operator's own fast-path commands are not reviewed: they typed them.
"""
from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from typing import Callable, Iterable, List, Optional

from .protocol import Node, Snapshot

MODES = ("risky", "all", "off")

#: Words that make a control risky when they appear in its label (whole words,
#: case-insensitive). Irreversible or outward-facing: money, messages, deletion,
#: account/permission changes, installs.
DEFAULT_RISKY_WORDS = (
    "send", "pay", "payment", "buy", "purchase", "order", "place order",
    "checkout", "check out", "transfer", "withdraw", "donate", "subscribe",
    "unsubscribe", "book", "reserve",
    "delete", "remove", "uninstall", "erase", "wipe", "reset", "factory reset",
    "format", "discard", "don't save", "clear data", "clear storage",
    "submit", "post", "publish", "share", "reply", "forward", "call", "dial",
    "sign out", "log out", "logout", "allow", "grant", "accept", "agree",
    "install", "confirm", "block", "report",
)
#: Affirmative buttons that only mean something in context ("OK" on "Delete 3
#: photos?"). Risky when some other on-screen text holds a risky word.
_AFFIRMATIVE = ("ok", "yes", "continue", "proceed", "i understand")
#: Fields whose submit is a lookup, not a send.
_SEARCHY = re.compile(r"search|find|query|url|address|filter", re.IGNORECASE)


@dataclass(frozen=True)
class Review:
    """Why an action needs approval, and what to show the operator."""

    summary: str   # "tap 'Send' (ref 12)"
    reason: str    # "its label contains 'send'"
    #: For targets without a ref (a raw-coordinate tap, Enter on the focused
    #: element) the device can't detect that the screen moved while the operator
    #: decided, so the controller re-observes after approval and acts only if this
    #: still returns True on the fresh snapshot.
    recheck: Optional[Callable[[Snapshot], bool]] = field(default=None, compare=False)


def _label(node: Node) -> str:
    return " ".join(filter(None, [node.text, node.desc]))


class RiskPolicy:
    """Classifies a model action as needing approval or not. Pure."""

    def __init__(self, mode: str = "risky", extra_words: Iterable[str] = ()) -> None:
        if mode not in MODES:
            raise ValueError(f"approval mode {mode!r}; expected one of {list(MODES)}")
        self.mode = mode
        words = [w.lower().strip() for w in (*DEFAULT_RISKY_WORDS, *extra_words) if w.strip()]
        self._words = re.compile(
            r"(?<![\w'])(" + "|".join(re.escape(w) for w in sorted(set(words), key=len, reverse=True))
            + r")(?![\w'])", re.IGNORECASE)

    def risky_word(self, text: str) -> Optional[str]:
        m = self._words.search(text or "")
        return m.group(1).lower() if m else None

    # -- per-action classification (returns None = no approval needed) -----------
    def tap(self, snap: Snapshot, node: Node, verb: str = "tap") -> Optional[Review]:
        summary = f"{verb} {_describe(node)}"
        if self.mode == "off":
            return None
        if self.mode == "all":
            return Review(summary, "approval mode is 'all'")
        labels = [_label(node)] + [_label(c) for c in _children(snap, node)]
        for text in labels:
            word = self.risky_word(text)
            if word:
                return Review(summary, f"its label contains {word!r}")
        own = " ".join(labels).strip().lower()
        if own in _AFFIRMATIVE:
            for other in snap.nodes:
                if other is node or other.parent == node.ref:
                    continue
                word = self.risky_word(_label(other))
                if word:
                    return Review(summary, f"it confirms something on screen that says "
                                           f"{_short(_label(other))!r}")
        return None

    def submit(self, snap: Snapshot, node: Node) -> Optional[Review]:
        summary = f"submit {_describe(node)}"
        if self.mode == "off":
            return None
        if self.mode == "all":
            return Review(summary, "approval mode is 'all'")
        hints = " ".join(filter(None, [node.view_id, node.text, node.desc]))
        if _SEARCHY.search(hints):
            return None
        return Review(summary, "submitting a field that isn't a search can send a message "
                               "or form")

    def point(self, snap: Optional[Snapshot], x: int, y: int) -> Optional[Review]:
        """A raw-coordinate tap: judge the smallest clickable node under it."""
        if self.mode == "off":
            return None
        node = _node_at(snap, x, y) if snap is not None else None
        fp = _fingerprint(node)
        recheck = lambda s: _fingerprint(_node_at(s, x, y)) == fp  # noqa: E731
        if node is None:
            return Review(f"tap at ({x}, {y})", "no identifiable control is under that point",
                          recheck)
        review = self.tap(snap, node, verb=f"tap at ({x}, {y}) on")
        return _with_recheck(review, recheck)

    def enter(self, snap: Optional[Snapshot]) -> Optional[Review]:
        """Enter on the focused element (Windows)."""
        if self.mode == "off":
            return None
        focused = _focused(snap)
        fp = _fingerprint(focused)
        recheck = lambda s: _fingerprint(_focused(s)) == fp  # noqa: E731
        if self.mode == "all":
            return Review("press Enter" + (f" on {_describe(focused)}" if focused else ""),
                          "approval mode is 'all'", recheck)
        if focused is None:
            return Review("press Enter", "nothing visibly focused, so the target is unknown",
                          recheck)
        if focused.has_flag("editable"):
            return _with_recheck(self.submit(snap, focused), recheck)
        return _with_recheck(self.tap(snap, focused, verb="press Enter on"), recheck)

    def plain(self, summary: str) -> Optional[Review]:
        """Actions with no risky target of their own (type, scroll, globals):
        reviewed only in mode ``all``."""
        return Review(summary, "approval mode is 'all'") if self.mode == "all" else None


def _children(snap: Snapshot, node: Node) -> List[Node]:
    """Descendants of ``node`` in the pruned tree (a clickable row's label usually
    sits in a child TextView)."""
    kids = {node.ref}
    out: List[Node] = []
    changed = True
    while changed:
        changed = False
        for n in snap.nodes:
            if n.parent in kids and n.ref not in kids:
                kids.add(n.ref)
                out.append(n)
                changed = True
    return out


def _fingerprint(node: Optional[Node]):
    """Identity of a target across snapshots (refs are per-version)."""
    return None if node is None else (node.cls, node.view_id, node.text, node.desc,
                                      tuple(node.bounds))


def _focused(snap: Optional[Snapshot]) -> Optional[Node]:
    return next((n for n in snap.nodes if n.has_flag("focused")), None) if snap else None


def _with_recheck(review: Optional[Review], recheck) -> Optional[Review]:
    if review is None:
        return None
    return Review(review.summary, review.reason, recheck)


def _node_at(snap: Optional[Snapshot], x: int, y: int) -> Optional[Node]:
    if snap is None:
        return None
    hits = [n for n in snap.nodes
            if n.has_flag("clickable") and n.bounds[0] <= x < n.bounds[2]
            and n.bounds[1] <= y < n.bounds[3]]
    if not hits:
        return None
    return min(hits, key=lambda n: (n.bounds[2] - n.bounds[0]) * (n.bounds[3] - n.bounds[1]))


def _short(text: str, n: int = 60) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def _describe(node: Node) -> str:
    label = _label(node)
    return f"{_short(label)!r} (ref {node.ref})" if label else f"{node.cls} (ref {node.ref})"


# --- asking the operator ----------------------------------------------------

@dataclass(frozen=True)
class Decision:
    approved: bool
    note: str = ""   # operator feedback on a refusal, or why it was refused


_YES = {"y", "yes", "allow", "approve", "ok"}
_NO = {"n", "no", "deny", "refuse", "cancel", "stop"}


class ApprovalBroker:
    """Asks the operator one question at a time and waits for the answer.

    ``prompt`` shows the question (the console's ``emit``); the console routes the
    next typed line to :meth:`answer` while :attr:`pending` is true. With
    ``interactive=False`` (``--once``, no console) every request is refused at
    once — there is no one to ask, and acting unasked is exactly what this gate
    exists to prevent."""

    def __init__(self, prompt: Callable[[str], None], timeout_s: float = 120.0,
                 interactive: bool = True,
                 redact: Callable[[str], str] = lambda s: s) -> None:
        self._prompt = prompt
        self._timeout = timeout_s
        self._interactive = interactive
        self._redact = redact
        self._future: Optional[asyncio.Future] = None
        self._lock = asyncio.Lock()

    @property
    def pending(self) -> bool:
        return self._future is not None and not self._future.done()

    async def request(self, review: Review) -> Decision:
        if not self._interactive:
            self._prompt(f"[approval] refused (no operator console): {review.summary}")
            return Decision(False, "there is no operator console to approve it "
                                   "(non-interactive run)")
        async with self._lock:
            self._future = asyncio.get_running_loop().create_future()
            self._prompt(f"[approval needed] the agent wants to {review.summary} — "
                         f"{review.reason}. Type y to allow once, n to refuse, or "
                         "anything else to refuse with that as feedback.")
            try:
                return await asyncio.wait_for(asyncio.shield(self._future), self._timeout)
            except asyncio.TimeoutError:
                self._prompt(f"[approval] no answer in {int(self._timeout)}s — refused")
                return Decision(False, f"the operator did not answer within "
                                       f"{int(self._timeout)}s")
            finally:
                if not self._future.done():
                    self._future.cancel()
                self._future = None

    def answer(self, line: str) -> bool:
        """Route an operator line to the open question. Returns False (line not
        consumed) when nothing is pending."""
        if not self.pending:
            return False
        word = line.strip().lower().rstrip(".!")
        if word in _YES:
            decision = Decision(True)
            self._prompt("[approval] allowed once")
        elif word in _NO:
            decision = Decision(False, "the operator refused")
            self._prompt("[approval] refused")
        else:
            decision = Decision(False, f"the operator refused and said: "
                                       f"{self._redact(line.strip())!r}")
            self._prompt("[approval] refused — your note goes to the agent")
        self._future.set_result(decision)
        return True

    def cancel(self) -> None:
        """Refuse any open question (operator quit)."""
        if self.pending:
            self._future.set_result(Decision(False, "the operator quit"))


def refusal_ack(review: Review, decision: Decision) -> str:
    """The tool result the model gets for a refused action."""
    return (f"NOT DONE — needs the operator's approval and was refused: "
            f"{review.summary} ({review.reason}). Reason: {decision.note}. "
            "Do not retry it or work around it with another action; tell the "
            "operator what you were trying to do and ask how to proceed.")
