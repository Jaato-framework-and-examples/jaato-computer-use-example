"""Set-of-marks annotation (03-DAEMON_DESIGN.md §5).

The tree and the bundled screenshot share one ``snapshotVersion`` (01 §12), so
the daemon can composite a numbered marker at each actionable node's ``bounds``
onto the frame — giving the VLM a pointing vocabulary that maps 1:1 back to the
``ref`` the agent then emits. Drawing lives here, never on-device: it is a
presentation/policy concern.
"""
from __future__ import annotations

from typing import List, Optional, Tuple


from .local_session import Observation
from .protocol import Node
from .redact import LabelRedactor

#: A redacted node's pixels are blanked only if it covers at most this share of
#: the screen. A big container whose *description* matched (a WebView titled with
#: a URL, say) can't be localised to where the text is drawn, and blanking it
#: would hide the whole screen; its label is still redacted in the tree text.
MASK_MAX_SCREEN_FRACTION = 0.25
_MASK_FILL = "#3a3a3a"

_MARK_BG = "#ff2d55"     # high-contrast marker fill
_MARK_FG = "#ffffff"     # label text
_BOX = "#00e0ff"         # node outline


def _visible(bounds: List[int], screen_w: int, screen_h: int) -> bool:
    """True if a node's bounds intersect the visible viewport. Off-screen rows of
    a scrollable list (RecyclerView) are still reported by the a11y tree, but they
    are NOT reliably actionable — performing a click on a recycled off-screen node
    lands on whatever visible sibling now occupies that view — so they must be
    scrolled into view before they can be tapped. Presenting only on-screen nodes
    forces that, and keeps the marker image aligned with the frame."""
    left, top, right, bottom = bounds
    return left < screen_w and right > 0 and top < screen_h and bottom > 0


def tree_text(obs: Observation, redactor: Optional[LabelRedactor] = None) -> str:
    """Render the pruned tree as compact text the model reads: one line per node — ``ref``,
    id-or-class, label, flags (Mali engine app: no bounds; the original adds them).
    This is the grounding vocabulary even when no image is available. With a
    ``redactor``, secret-looking spans in labels are replaced (a11y/redact.py)."""
    snap = obs.snapshot
    sw = int(snap.screen.get("width") or 0)
    sh = int(snap.screen.get("height") or 0)
    nodes = snap.nodes
    visible = [n for n in nodes if _visible(n.bounds, sw, sh)] if (sw and sh) else list(nodes)
    hidden = len(nodes) - len(visible)
    header = (f"pkg={snap.pkg} activity={snap.activity} "
              f"v{snap.version} nodes={len(visible)} on screen")
    if hidden:
        header += f" (+{hidden} off screen — scroll to reveal them)"
    lines: List[str] = [header]
    for n in visible:
        # (Mali engine app) compact for a 4096-token context: no bounds (coordinates are the
        # controller's business: its recovery taps at a node's bounds by itself), the view id
        # without its package prefix (the header has pkg=), and short class names.
        ident = n.view_id.split("/")[-1] if n.view_id else (n.cls or "").split(".")[-1]
        flags = _render_flags(n.flags)
        label = (n.text or n.desc or "").replace("\n", " ")
        if redactor is not None:
            label = redactor.clean(label)
        lines.append(f"[{n.ref}] {ident} {label!r} <{flags}>")
    return "\n".join(lines)


_SCROLL_DIR_FLAGS = {
    "scrollableDown": "down", "scrollableUp": "up",
    "scrollableLeft": "left", "scrollableRight": "right",
}


def _render_flags(flags: List[str]) -> str:
    """Fold the capability-companion tokens into their parent so the model can read
    an element's affordances at a glance (01-PROTOCOL §8):
    - ``scrollableDown/Up/Left/Right`` -> ``scrollable:down,up`` — tells a vertical
      feed from a horizontal pager, two nodes that otherwise read identically.
    - ``imeEnter`` -> ``editable:submit`` — marks which field can be submitted
      (screen_submit) after typing, instead of the model guessing.
    Other flags pass through unchanged, in order; a device that omits the companion
    tokens just renders a bare ``scrollable`` / ``editable``."""
    dirs = [_SCROLL_DIR_FLAGS[f] for f in flags if f in _SCROLL_DIR_FLAGS]
    has_submit = "imeEnter" in flags
    out: List[str] = []
    for f in flags:
        if f in _SCROLL_DIR_FLAGS or f == "imeEnter":
            continue  # folded into scrollable / editable
        if f == "scrollable" and dirs:
            out.append(f"scrollable:{','.join(dirs)}")
        elif f == "editable" and has_submit:
            out.append("editable:submit")
        else:
            out.append(f)
    return ",".join(out)
