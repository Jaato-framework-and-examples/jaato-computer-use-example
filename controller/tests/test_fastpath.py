"""Local fast path (a11y/fastpath.py): the closed command grammar, target
resolution that defers instead of guessing, and execution through the
controller's normal act/settle cycle."""
import asyncio
from types import SimpleNamespace

import pytest

from a11y import fastpath
from a11y.fastpath import Command, parse, scroll_target, tap_target
from a11y.protocol import Node, Snapshot


def _snap(nodes, w=1080, h=2400):
    return Snapshot(version=7, pkg="com.android.settings", activity=None,
                    screen={"width": w, "height": h}, nodes=nodes)


# --- parse --------------------------------------------------------------------

@pytest.mark.parametrize("line,expected", [
    ("scroll down", Command("scroll", "down", "scroll down")),
    ("Please scroll up.", Command("scroll", "up", "scroll up")),
    ("can you scroll the page left please", Command("scroll", "left", "scroll the page left")),
    ("page down", Command("scroll", "down", "page down")),
    ("go back", Command("global", "BACK", "go back")),
    ("Home", Command("global", "HOME", "home")),
    ("show recent apps", Command("global", "RECENTS", "show recent apps")),
    ("tap Wi-Fi", Command("tap", "wi-fi", "tap wi-fi")),
    ("click on the Save button", Command("tap", "save button", "click on the save button")),
])
def test_parse_android(line, expected):
    assert parse(line, "android") == expected


@pytest.mark.parametrize("line,expected", [
    ("open the start menu", Command("global", "START_MENU", "open the start menu")),
    ("close this window", Command("global", "CLOSE_WINDOW", "close this window")),
    ("alt tab", Command("global", "SWITCH_WINDOW", "alt tab")),
    ("press enter", Command("key", "ENTER", "press enter")),
    ("scroll down", Command("scroll", "down", "scroll down")),
])
def test_parse_windows(line, expected):
    assert parse(line, "windows") == expected


@pytest.mark.parametrize("line", [
    "open the settings app",              # needs the model (multi-step)
    "scroll down until you find bluetooth",
    "what is on the screen?",
    "scroll down a lot",
    "tap",
    "",
    "tap " + "x" * 200,                    # too long to be a label
])
def test_parse_rejects_anything_not_exact(line):
    assert parse(line, "android") is None


def test_parse_is_platform_gated():
    assert parse("go back", "windows") is None          # no BACK global on Windows
    assert parse("start menu", "android") is None
    assert parse("press enter", "android") is None      # Android can't inject keys
    assert parse("scroll down", "symbian") is None


# --- scroll target --------------------------------------------------------------

def test_scroll_picks_largest_container_that_can_move_that_way():
    small = Node(1, "RecyclerView", [0, 0, 1080, 300], ["scrollable", "scrollableDown"])
    big = Node(2, "RecyclerView", [0, 300, 1080, 2400], ["scrollable", "scrollableDown"])
    assert scroll_target(_snap([small, big]), "down")[0] is big


def test_scroll_skips_containers_that_cannot_move_that_way():
    at_top = Node(2, "RecyclerView", [0, 0, 1080, 2400], ["scrollable", "scrollableDown"])
    pager = Node(3, "ViewPager", [0, 0, 1080, 400], ["scrollable", "scrollableRight"])
    assert scroll_target(_snap([at_top, pager]), "up") == (None, "nothing on screen can scroll up")
    assert scroll_target(_snap([at_top, pager]), "right")[0] is pager


def test_scroll_declines_on_a_tie_and_ignores_offscreen():
    a = Node(1, "List", [0, 0, 540, 2400], ["scrollable"])
    b = Node(2, "List", [540, 0, 1080, 2400], ["scrollable"])
    node, why = scroll_target(_snap([a, b]), "down")
    assert node is None and "several" in why
    off = Node(3, "List", [0, 3000, 1080, 6000], ["scrollable"])
    assert scroll_target(_snap([off]), "down")[0] is None


# --- tap target -------------------------------------------------------------------

def test_tap_resolves_label_to_clickable_ancestor():
    row = Node(1, "LinearLayout", [0, 100, 1080, 250], ["clickable"])
    text = Node(2, "TextView", [40, 120, 400, 180], [], text="Network & internet", parent=1)
    assert tap_target(_snap([row, text]), "network & internet")[0] is row


def test_tap_matches_desc_and_drops_trailing_button():
    btn = Node(5, "ImageButton", [0, 0, 100, 100], ["clickable"], desc="Save")
    assert tap_target(_snap([btn]), "save button")[0] is btn


def test_tap_declines_when_ambiguous_missing_or_unclickable():
    a = Node(1, "Button", [0, 0, 100, 100], ["clickable"], text="OK")
    b = Node(2, "Button", [0, 200, 100, 300], ["clickable"], text="OK")
    node, why = tap_target(_snap([a, b]), "ok")
    assert node is None and "2 controls" in why
    assert tap_target(_snap([a]), "cancel")[0] is None
    plain = Node(3, "TextView", [0, 0, 100, 100], [], text="Title")
    assert tap_target(_snap([plain]), "title")[0] is None


def test_tap_ignores_offscreen_matches():
    on = Node(1, "Button", [0, 0, 100, 100], ["clickable"], text="Next")
    off = Node(2, "Button", [0, 5000, 100, 5100], ["clickable"], text="Next")
    assert tap_target(_snap([on, off]), "next")[0] is on


# --- execute ----------------------------------------------------------------------

class _FakeController:
    def __init__(self, snap):
        self.platform = "android"
        self._snap = snap
        self.calls = []

    async def first_observation(self):
        self.calls.append(("observe",))
        return SimpleNamespace(snapshot=self._snap)

    async def global_action(self, name, review=True):
        assert review is False, "fast path must bypass approval"
        self.calls.append(("global", name))
        return f"GLOBAL {name} ok"

    async def press_key(self, key, review=True):
        assert review is False, "fast path must bypass approval"
        self.calls.append(("key", key))
        return f"PRESS_KEY {key} ok"

    async def act_ref(self, ref, action, review=True):
        assert review is False, "fast path must bypass approval"
        self.calls.append(("act", ref, action.action))
        return f"{action.action} ref {ref} ok"


def test_execute_global_needs_no_observe():
    c = _FakeController(_snap([]))
    out = asyncio.run(fastpath.execute(Command("global", "BACK", "go back"), c))
    assert out.handled and c.calls == [("global", "BACK")]


def test_execute_scroll_observes_fresh_then_acts_on_resolved_ref():
    lst = Node(4, "RecyclerView", [0, 0, 1080, 2400], ["scrollable", "scrollableDown"])
    c = _FakeController(_snap([lst]))
    out = asyncio.run(fastpath.execute(Command("scroll", "down", "scroll down"), c))
    assert out.handled
    assert c.calls == [("observe",), ("act", 4, "SCROLL_DOWN")]


def test_execute_declines_without_acting():
    c = _FakeController(_snap([]))
    out = asyncio.run(fastpath.execute(Command("tap", "wi-fi", "tap wi-fi"), c))
    assert not out.handled and "no clickable" in out.detail
    assert c.calls == [("observe",)]        # looked, never acted


def test_model_note_lists_local_commands():
    note = fastpath.model_note([("scroll down", "SCROLL_DOWN ok"), ("go back", "BACK ok")])
    assert "'scroll down' -> SCROLL_DOWN ok" in note and "screen_observe" in note
