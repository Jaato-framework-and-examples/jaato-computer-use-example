"""Local fast path: run simple, exact operator commands without the model.

An operator line like ``scroll down``, ``go back`` or ``tap Wi-Fi`` needs no
vision model: the controller already holds the tree and can ground it itself.
Sending it through the LLM costs a full round-trip (screenshot upload, inference,
tool call) for a decision that is mechanical. This module recognises a small,
closed grammar of such commands and executes them straight through the
:class:`~a11y.controller.Controller` — the same act -> settle -> re-observe cycle
(and audit trail) the ``screen_*`` tools use.

Rules that keep it safe and predictable:

- **Whole-phrase match only.** The line must be exactly one known command (after
  stripping a little politeness). Anything else — compound requests, questions,
  fuzzy phrasing — goes to the model unchanged.
- **Defer, never guess.** A command that needs a target (scroll / tap) is
  resolved against a FRESH observation. Zero or several candidates means the
  fast path declines and the line goes to the model — it never picks the one it
  thinks you meant (the same contract the device holds for selectors).
- **No orchestration.** Each command is one device primitive. Multi-step
  sequences (e.g. launching an app via Start -> type -> Enter) stay with the
  model.
- **Platform-gated.** A command is only recognised on a platform that implements
  it (BACK/HOME/RECENTS on Android; Start / Alt+F4 / Alt+Tab / Enter on Windows).

The parse step (:func:`parse`) is pure, so the grammar is unit-testable without a
device; :func:`execute` does the (async) device work.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

from .protocol import Action, Node, Snapshot

log = logging.getLogger("a11y.fastpath")

#: Longest tap label accepted; longer lines are almost certainly not a label.
MAX_LABEL = 80


@dataclass(frozen=True)
class Command:
    """One recognised fast-path command.

    ``kind`` is ``global`` (a GLOBAL action), ``key`` (focus-directed key press),
    ``scroll`` (``arg`` = direction) or ``tap`` (``arg`` = the label to match).
    ``phrase`` is the normalised operator text, for display/notes.
    """

    kind: str
    arg: str
    phrase: str


# --- parsing ----------------------------------------------------------------

_LEAD = re.compile(r"^(?:(?:hey|ok|okay)[, ]+)?(?:(?:please|can you|could you|would you)\s+)*")
_TRAIL = re.compile(r"(?:[\s,]+please)?[\s.!?]*$")


def normalise(line: str) -> str:
    """Lower-case, collapse whitespace, drop leading/trailing politeness and
    trailing punctuation. ``"Please scroll down."`` -> ``"scroll down"``."""
    s = " ".join(line.strip().lower().split())
    s = _LEAD.sub("", s)
    s = _TRAIL.sub("", s)
    return s.strip()


_SCROLL = re.compile(r"^scroll (?:the (?:page|list|screen) )?(down|up|left|right)$")
_PAGE = re.compile(r"^page (down|up)$")
# "press" is deliberately absent: "press back"/"press enter" are globals/keys,
# matched before this, and "press X" for an on-screen control is rare enough to
# leave with the model.
_TAP = re.compile(r"^(?:tap|click)(?: on)? (?:the )?(.+)$")

_ANDROID_GLOBALS = {
    "back": "BACK", "go back": "BACK", "press back": "BACK",
    "home": "HOME", "go home": "HOME", "press home": "HOME",
    "home screen": "HOME", "go to the home screen": "HOME", "go to home screen": "HOME",
    "recents": "RECENTS", "recent apps": "RECENTS", "open recents": "RECENTS",
    "show recent apps": "RECENTS", "app switcher": "RECENTS",
}
_WINDOWS_GLOBALS = {
    "start": "START_MENU", "start menu": "START_MENU", "open start": "START_MENU",
    "open start menu": "START_MENU", "open the start menu": "START_MENU",
    "close window": "CLOSE_WINDOW", "close this window": "CLOSE_WINDOW",
    "close the window": "CLOSE_WINDOW",
    "switch window": "SWITCH_WINDOW", "switch windows": "SWITCH_WINDOW",
    "switch apps": "SWITCH_WINDOW", "alt tab": "SWITCH_WINDOW", "alt+tab": "SWITCH_WINDOW",
}
_WINDOWS_KEYS = {"enter": "ENTER", "press enter": "ENTER", "hit enter": "ENTER"}


def parse(line: str, platform: str) -> Optional[Command]:
    """Return the fast-path command ``line`` names on ``platform``, or ``None``
    if it isn't one (-> the line goes to the model). Pure: no device access."""
    s = normalise(line)
    if not s:
        return None
    if platform == "android" and s in _ANDROID_GLOBALS:
        return Command("global", _ANDROID_GLOBALS[s], s)
    if platform == "windows":
        if s in _WINDOWS_GLOBALS:
            return Command("global", _WINDOWS_GLOBALS[s], s)
        if s in _WINDOWS_KEYS:
            return Command("key", _WINDOWS_KEYS[s], s)
    if platform not in ("android", "windows"):
        return None
    m = _SCROLL.match(s) or _PAGE.match(s)
    if m:
        return Command("scroll", m.group(1), s)
    m = _TAP.match(s)
    if m:
        label = m.group(1).strip()
        if 0 < len(label) <= MAX_LABEL:
            return Command("tap", label, s)
    return None


# --- resolution against a snapshot (pure) -----------------------------------

def _on_screen(node: Node, snap: Snapshot) -> bool:
    sw = int(snap.screen.get("width") or 0)
    sh = int(snap.screen.get("height") or 0)
    if not (sw and sh):
        return True
    left, top, right, bottom = node.bounds
    return left < sw and right > 0 and top < sh and bottom > 0


def _area(node: Node, snap: Snapshot) -> int:
    """Visible area of ``node`` clipped to the screen."""
    sw = int(snap.screen.get("width") or 0) or 10**9
    sh = int(snap.screen.get("height") or 0) or 10**9
    left, top, right, bottom = node.bounds
    w = max(0, min(right, sw) - max(left, 0))
    h = max(0, min(bottom, sh) - max(top, 0))
    return w * h


_DIR_FLAG = {"down": "scrollableDown", "up": "scrollableUp",
             "left": "scrollableLeft", "right": "scrollableRight"}


def scroll_target(snap: Snapshot, direction: str) -> Tuple[Optional[Node], str]:
    """Pick the container a bare ``scroll <direction>`` means: the LARGEST on-
    screen scrollable that can move that way. Nodes advertising directional
    capability (``scrollableDown`` …) are filtered by it; a node that advertises
    none is kept (it may still scroll — the device will say NOT_ACTIONABLE if
    not). A tie for largest is ambiguous -> decline. Returns ``(node, reason)``;
    ``node`` is ``None`` when declining."""
    cands = []
    for n in snap.nodes:
        if not n.has_flag("scrollable") or not _on_screen(n, snap):
            continue
        directional = [f for f in n.flags if f in _DIR_FLAG.values()]
        if directional and _DIR_FLAG[direction] not in directional:
            continue
        cands.append(n)
    if not cands:
        return None, f"nothing on screen can scroll {direction}"
    cands.sort(key=lambda n: _area(n, snap), reverse=True)
    if len(cands) > 1 and _area(cands[0], snap) == _area(cands[1], snap):
        return None, f"several equally large containers can scroll {direction}"
    return cands[0], ""


def _norm_label(text: Optional[str]) -> str:
    return " ".join((text or "").lower().split())


def tap_target(snap: Snapshot, label: str) -> Tuple[Optional[Node], str]:
    """Resolve ``tap <label>`` to exactly one clickable on-screen node.

    A node matches when its text or content-description equals ``label``
    (case/whitespace-insensitive) — also with a trailing ``button`` dropped
    ("tap the save button" -> "save"). A matching node that isn't clickable
    itself (a label TextView inside a clickable row) resolves to its nearest
    clickable ancestor. Exactly one distinct clickable must result; zero or
    several -> decline."""
    wanted = {_norm_label(label)}
    if label.endswith(" button") and len(label) > len(" button"):
        wanted.add(_norm_label(label[: -len(" button")]))
    by_ref = {n.ref: n for n in snap.nodes}

    def clickable_self_or_ancestor(n: Node) -> Optional[Node]:
        seen = set()
        cur: Optional[Node] = n
        while cur is not None and cur.ref not in seen:
            if cur.has_flag("clickable"):
                return cur
            seen.add(cur.ref)
            cur = by_ref.get(cur.parent) if cur.parent is not None else None
        return None

    hits = {}
    for n in snap.nodes:
        if not _on_screen(n, snap):
            continue
        if _norm_label(n.text) in wanted or _norm_label(n.desc) in wanted:
            target = clickable_self_or_ancestor(n)
            if target is not None and _on_screen(target, snap):
                hits[target.ref] = target
    if not hits:
        return None, f"no clickable {label!r} on screen"
    if len(hits) > 1:
        return None, f"{len(hits)} controls on screen are labelled {label!r}"
    return next(iter(hits.values())), ""


# --- execution ----------------------------------------------------------------

@dataclass
class Outcome:
    """Result of trying a command locally. ``handled`` False means it was
    declined (``detail`` says why) and the line should go to the model."""

    handled: bool
    detail: str


async def execute(cmd: Command, controller) -> Outcome:
    """Run ``cmd`` on the device through ``controller``.

    Target-bearing commands (scroll / tap) first re-observe, so they resolve
    against what is on screen NOW — not a snapshot from the last model turn
    (the operator may have touched the device since)."""
    if cmd.kind == "global":
        return Outcome(True, await controller.global_action(cmd.arg, review=False))
    if cmd.kind == "key":
        return Outcome(True, await controller.press_key(cmd.arg, review=False))

    obs = await controller.first_observation()
    snap = obs.snapshot
    if cmd.kind == "scroll":
        node, why = scroll_target(snap, cmd.arg)
        if node is None:
            return Outcome(False, why)
        return Outcome(True, await controller.act_ref(node.ref, Action.scroll_dir(cmd.arg),
                                                      review=False))
    if cmd.kind == "tap":
        node, why = tap_target(snap, cmd.arg)
        if node is None:
            return Outcome(False, why)
        # The operator typed this command, so it is not put back to them.
        return Outcome(True, await controller.act_ref(node.ref, Action.click(), review=False))
    raise ValueError(f"unknown fast-path command kind {cmd.kind!r}")


def model_note(done: List[Tuple[str, str]]) -> str:
    """A note for the model's next turn listing what the operator ran locally,
    so its picture of the screen isn't silently out of date."""
    lines = [f"  - {phrase!r} -> {ack}" for phrase, ack in done]
    return ("(Note: since your last turn the operator ran these commands directly on "
            "the device, without you:\n" + "\n".join(lines) +
            "\nThe screen has changed — call screen_observe before acting.)")
