"""Label redaction (a11y/redact.py) and every place it is applied before text
reaches the model: tree text, set-of-marks pixels, acks, window titles, config."""
import io
import textwrap
from types import SimpleNamespace

import pytest
from PIL import Image

from a11y import annotate, config
from a11y.device_session import Observation
from a11y.host_tools import screen_result, windows_text
from a11y.protocol import Node, Snapshot
from a11y.redact import NOOP, LabelRedactor

R = LabelRedactor()  # defaults: secret, email, number


# --- the filter -----------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("Signed in as bob.smith@example.co.uk", "Signed in as [redacted:email]"),
    ("Your code is 482913", "Your code is [redacted:number]"),
    ("Card 4111-1111-1111-1111", "Card [redacted:number]"),
    ("Call +1 555 010 9999", "Call +[redacted:number]"),
    ("export KEY=sk-proj-abcdefghijklmnop", "export KEY=[redacted:secret]"),
    ("token ghp_ABCDEFGHIJKLMNOPQRST1234", "token [redacted:secret]"),
    ("Authorization: Bearer abc.def.ghi123", "Authorization: [redacted:secret]"),
    ("id a1b2c3d4e5f6g7h8i9j0k1l2m3", "id [redacted:secret]"),
])
def test_redacts_secret_shapes(text, expected):
    assert R.clean(text) == expected


@pytest.mark.parametrize("text", [
    "Network & internet", "Wi-Fi", "Battery 87%", "12:30", "Storage 128 GB",
    "Security update: 2026-12-01", "Build 12345", "Password", "Change password",
    "https://example.com/page",           # url is opt-in
    "AccessibilityServiceSettings",       # long but no digits -> not a token
])
def test_leaves_ordinary_labels_alone(text):
    assert R.clean(text) == text and not R.redacts(text)


def test_url_category_is_opt_in_and_unknown_category_fails_loud():
    assert LabelRedactor(["url"]).clean("see https://x.io/a?b=1 now") == "see [redacted:url] now"
    with pytest.raises(ValueError):
        LabelRedactor(["emails"])


def test_noop_and_empty_inputs():
    assert NOOP.clean("bob@example.com") == "bob@example.com"
    assert not NOOP.enabled
    assert R.clean(None) is None and R.clean("") == ""


# --- applied: tree text + pixels ------------------------------------------------------

def _obs(nodes, w=100, h=100, color=(255, 255, 255)):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="PNG")
    snap = Snapshot(version=3, pkg="com.example", activity=None,
                    screen={"width": w, "height": h}, nodes=nodes)
    return Observation(snapshot=snap, image=buf.getvalue())


def test_tree_text_redacts_labels_but_keeps_the_node():
    obs = _obs([Node(1, "TextView", [0, 0, 50, 10], ["clickable"], text="me@example.com")])
    assert "me@example.com" in annotate.tree_text(obs)              # no redactor: raw
    text = annotate.tree_text(obs, R)
    assert "me@example.com" not in text and "[1] TextView '[redacted:email]'" in text


def test_set_of_marks_blanks_redacted_nodes_only():
    secret = Node(1, "TextView", [60, 60, 90, 70], [], text="OTP 123456")
    plain = Node(2, "TextView", [60, 80, 90, 90], [], text="Settings")
    obs = _obs([secret, plain])
    img = Image.open(io.BytesIO(annotate.set_of_marks(obs, R))).convert("RGB")
    assert img.getpixel((75, 65)) != (255, 255, 255)    # redacted node blanked
    assert img.getpixel((75, 85)) == (255, 255, 255)    # ordinary node untouched
    raw = Image.open(io.BytesIO(annotate.set_of_marks(obs))).convert("RGB")
    assert raw.getpixel((75, 65)) == (255, 255, 255)    # no redactor: untouched


def test_huge_redacted_container_is_not_blanked():
    big = Node(1, "WebView", [0, 0, 100, 100], [], desc="inbox for me@example.com")
    assert annotate.redacted_regions(_obs([big]), R) == []
    assert "[redacted:email]" in annotate.tree_text(_obs([big]), R)


# --- applied: acks, window titles ---------------------------------------------------

def test_screen_result_redacts_the_ack():
    ctl = SimpleNamespace(labels=R, pending_observation=None)
    out = screen_result(ctl, "CLICK on text=Code 553311,index=0 -> settled")
    assert out["result"] == "CLICK on text=Code [redacted:number],index=0 -> settled"


def test_windows_text_redacts_titles():
    data = {"windows": [{"id": 1, "title": "Inbox - me@example.com - Mail",
                         "exePath": "C:\\x\\mail.exe", "foreground": True}]}
    out = windows_text(data, R)
    assert "me@example.com" not in out and "[redacted:email]" in out


# --- config -----------------------------------------------------------------------

def _load(tmp_path, redaction_yaml):
    (tmp_path / "a11y-bridge.yaml").write_text(textwrap.dedent(f"""
        listen: {{unsafe_no_auth: true}}
        redaction:
        {textwrap.indent(redaction_yaml, '  ')}
    """))
    return config.load(str(tmp_path))


def test_config_defaults_custom_and_off(tmp_path):
    assert _load(tmp_path, "mask_password_nodes: true").label_redactor.categories == \
        ("email", "secret", "number")
    assert _load(tmp_path, "labels: [url]").label_redactor.categories == ("url",)
    assert not _load(tmp_path, "labels: []").label_redactor.enabled
    with pytest.raises(ValueError):
        _load(tmp_path, "labels: [bogus]")
    # Never leaks into the wire redaction dict sent to the device.
    assert "labels" not in _load(tmp_path, "labels: [url]").redaction
