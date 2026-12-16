"""The premium detector against jaato-premium's REAL analyzer and this
workspace's .jaato/redaction.json. Skipped unless jaato-premium[pseudonymization]
and a spaCy English model are installed (JAATO_REDACTION_SPACY_MODEL picks one;
default en_core_web_sm here, the smallest)."""
import importlib.util
import os

import pytest

from a11y import redact

pytest.importorskip("jaato_premium.pseudonymization")
MODEL = os.environ.get("JAATO_REDACTION_SPACY_MODEL", "en_core_web_sm")
if importlib.util.find_spec(MODEL) is None:
    pytest.skip(f"spaCy model {MODEL} not installed", allow_module_level=True)

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def detector():
    d = redact.build("auto", redact.DEFAULT_CATEGORIES, WS,
                     os.path.join(WS, ".jaato", "profiles", "a11y-controller.yaml"),
                     environ={"JAATO_REDACTION_SPACY_MODEL": MODEL})
    assert d.mode == "premium"
    return d


@pytest.mark.parametrize("text", [
    "Signed in as bob.smith@example.com",
    "Message from John Smith",
    "Card 4111 1111 1111 1111",
    "Your verification code is 482913",          # redaction.json ONE_TIME_CODE
    "export OPENAI=sk-proj-abcdefghijklmnop",     # redaction.json API_KEY
])
def test_flags_sensitive_labels(detector, text):
    assert detector.redacts(text)
    assert detector.clean(text) == text          # text is the daemon's job


@pytest.mark.parametrize("text", ["Wi-Fi", "Network & internet", "Settings",
                                  "Bluetooth", "Battery 87%", "Open Chrome"])
def test_leaves_ordinary_labels(detector, text):
    assert not detector.redacts(text)


def test_bare_number_needs_a_code_word(detector):
    # ONE_TIME_CODE is context_required: "code"/"otp"/... must be near.
    assert not detector.redacts("Android version 16")


def test_profile_excludes_date_time_and_location():
    """The workspace profile lets the agent read clocks, dates and places
    (JAATO_REDACTION_EXCLUDED_ENTITIES), and the detector honours it."""
    d = redact.build("auto", redact.DEFAULT_CATEGORIES, WS,
                     os.path.join(WS, ".jaato", "profiles", "a11y-controller.yaml"),
                     environ={"JAATO_REDACTION_SPACY_MODEL": MODEL})
    for text in ["12:30", "Today", "Alarm 7:00 AM", "Tue, Dec 16", "Paris", "Madrid weather"]:
        assert not d.redacts(text), text
    assert d.redacts("Message from John Smith")   # names still hidden
