"""Human approval for risky model actions (a11y/approval.py + the Controller gate):
the risk policy, the broker that asks the operator, and the guarantees the gate
holds in the act path — ask inside the act lock, act only on yes, never
re-target an approved action, never ask about the operator's own commands."""
import asyncio

import pytest

from a11y.approval import (ApprovalBroker, Decision, Review, RiskPolicy,
                           refusal_ack)
from a11y.controller import Controller
from a11y.device_session import Observation
from a11y.protocol import Action, Node, Snapshot
from a11y.wire import DeviceError, ErrorCode


def _snap(nodes, version=5):
    return Snapshot(version=version, pkg="com.x", activity=None,
                    screen={"width": 1000, "height": 2000}, nodes=nodes)


def btn(ref, text=None, desc=None, bounds=(0, 0, 100, 100), flags=("clickable",),
        parent=None, view_id=None):
    return Node(ref, "Button", list(bounds), list(flags), view_id=view_id,
                text=text, desc=desc, parent=parent)


P = RiskPolicy()


# --- policy -----------------------------------------------------------------------

@pytest.mark.parametrize("label", ["Send", "Pay now", "Delete", "Sign out", "Allow",
                                   "Place order", "Uninstall", "Don't save", "Factory reset"])
def test_risky_labels_need_approval(label):
    r = P.tap(_snap([btn(1, label)]), btn(1, label))
    assert r is not None and f"ref 1" in r.summary


@pytest.mark.parametrize("label", ["Wi-Fi", "Settings", "Network & internet", "Back",
                                   "Search", "Sender name", "Deleted items"])
def test_ordinary_labels_pass(label):
    assert P.tap(_snap([btn(1, label)]), btn(1, label)) is None


def test_label_in_child_textview_counts():
    row = btn(1, bounds=(0, 0, 1000, 150))
    text = Node(2, "TextView", [20, 20, 400, 80], [], text="Remove account", parent=1)
    assert P.tap(_snap([row, text]), row) is not None


def test_ok_is_risky_only_when_it_confirms_something_risky():
    ok = btn(2, "OK", bounds=(600, 1200, 800, 1300))
    prompt = Node(1, "TextView", [100, 1000, 900, 1100], [], text="Delete 3 photos?")
    assert P.tap(_snap([prompt, ok]), ok) is not None
    harmless = Node(1, "TextView", [100, 1000, 900, 1100], [], text="Location is on")
    assert P.tap(_snap([harmless, ok]), ok) is None


def test_submit_is_risky_unless_it_is_a_search():
    chat = Node(1, "EditText", [0, 0, 900, 100], ["editable"], view_id="com.x:id/compose")
    search = Node(2, "EditText", [0, 0, 900, 100], ["editable"], view_id="com.x:id/search_src_text")
    assert P.submit(_snap([chat]), chat) is not None
    assert P.submit(_snap([search]), search) is None


def test_raw_tap_judges_the_node_under_it_and_unknown_is_risky():
    send = btn(1, "Send", bounds=(800, 1800, 1000, 2000))
    snap = _snap([send, btn(2, "Wi-Fi", bounds=(0, 0, 500, 100))])
    assert P.point(snap, 900, 1900) is not None
    assert P.point(snap, 100, 50) is None
    unknown = P.point(snap, 500, 1000)
    assert unknown is not None and "no identifiable control" in unknown.reason


def test_enter_judges_the_focused_element():
    start_search = Node(1, "Edit", [0, 0, 500, 50], ["editable", "focused"], text="Search box")
    mail_body = Node(1, "Edit", [0, 0, 500, 50], ["editable", "focused"], view_id="Body")
    assert P.enter(_snap([start_search])) is None
    assert P.enter(_snap([mail_body])) is not None
    assert P.enter(_snap([])) is not None          # nothing focused: unknown target


def test_modes_and_extra_words():
    plain = btn(1, "Wi-Fi")
    assert RiskPolicy("all").tap(_snap([plain]), plain) is not None
    assert RiskPolicy("all").plain("press BACK") is not None
    assert P.plain("press BACK") is None
    assert RiskPolicy("off").tap(_snap([btn(1, "Send")]), btn(1, "Send")) is None
    assert RiskPolicy("off").point(_snap([]), 1, 1) is None
    archive = btn(1, "Archive")
    assert P.tap(_snap([archive]), archive) is None
    assert RiskPolicy(extra_words=["archive"]).tap(_snap([archive]), archive) is not None
    with pytest.raises(ValueError):
        RiskPolicy("sometimes")


# --- broker -----------------------------------------------------------------------

REVIEW = Review("tap 'Send' (ref 1)", "its label contains 'send'")


def _ask(answer_line, timeout=5.0, interactive=True):
    """Request approval and answer it with ``answer_line`` (None = never answer)."""
    shown = []

    async def go():
        broker = ApprovalBroker(shown.append, timeout_s=timeout, interactive=interactive,
                                redact=lambda s: s.replace("123456", "[x]"))
        task = asyncio.ensure_future(broker.request(REVIEW))
        await asyncio.sleep(0)
        if answer_line is not None:
            assert broker.pending
            assert broker.answer(answer_line)
        decision = await task
        assert not broker.pending and not broker.answer("y")   # nothing left open
        return decision

    return asyncio.run(go()), shown


def test_yes_allows_and_no_refuses():
    assert _ask("y")[0].approved
    assert _ask("Yes.")[0].approved
    d, shown = _ask("n")
    assert not d.approved and "refused" in d.note
    assert any("approval needed" in s and "tap 'Send'" in s for s in shown)


def test_other_text_refuses_with_redacted_feedback():
    d, _ = _ask("no, use code 123456 instead")
    assert not d.approved and "use code [x] instead" in d.note


def test_timeout_and_non_interactive_refuse():
    d, _ = _ask(None, timeout=0.01)
    assert not d.approved and "did not answer" in d.note
    d, shown = _ask(None, interactive=False)
    assert not d.approved and "no operator console" in d.note


def test_refusal_ack_tells_the_model_not_to_work_around_it():
    ack = refusal_ack(REVIEW, Decision(False, "the operator refused"))
    assert ack.startswith("NOT DONE") and "Do not retry" in ack


# --- the gate in the Controller act path ------------------------------------------

class _Session:
    """Records acts; optionally STALEs every act (the screen moved)."""

    def __init__(self, snap, stale=False):
        self.current_snapshot = snap
        self.alive = True
        self.bye_reason = None
        self.platform = "android"
        self.stale = stale
        self.acts = []

    async def act(self, selector, action, settle_override=None):
        self.acts.append((selector, action.action))
        if self.stale:
            raise DeviceError(ErrorCode.STALE, "moved")
        return {"resolved": True}

    async def await_settled(self, timeout):
        raise DeviceError(ErrorCode.TIMEOUT, "no settle")

    async def observe(self, screenshot=True, screenshot_params=None):
        return Observation(snapshot=self.current_snapshot, image=None)

    async def configure(self, *a, **k):
        pass


class _Audit:
    def __init__(self):
        self.rows = []

    def record(self, selector, action, frm, to, reason):
        self.rows.append((action.action, reason))


class _Approver:
    """Scripted operator: answers in order; records what it was asked."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.asked = []

    async def request(self, review):
        self.asked.append(review.summary)
        await asyncio.sleep(0.01)
        return Decision(self.answers.pop(0), "the operator refused")


def _ctl(session, approver, audit=None):
    return Controller(session, audit=audit or _Audit(), package_scope=["com.x"],
                      screenshot_defaults={}, redaction={}, follow_foreground=False,
                      policy=RiskPolicy(), approver=approver)


SCREEN = [btn(1, "Send", bounds=(0, 0, 100, 100)), btn(2, "Wi-Fi", bounds=(0, 200, 100, 300))]


def test_refused_action_never_reaches_the_device_and_is_audited():
    sess, audit, appr = _Session(_snap(SCREEN)), _Audit(), _Approver(False)
    ack = asyncio.run(_ctl(sess, appr, audit).act_ref(1, Action.click()))
    assert ack.startswith("NOT DONE") and sess.acts == []
    assert appr.asked == ["tap 'Send' (ref 1)"]
    assert audit.rows == [("CLICK", "refused: the operator refused")]


def test_approved_action_acts_and_safe_one_is_not_asked():
    sess, appr = _Session(_snap(SCREEN)), _Approver(True)
    ctl = _ctl(sess, appr)
    assert "NOT DONE" not in asyncio.run(ctl.act_ref(1, Action.click()))
    asyncio.run(ctl.act_ref(2, Action.click()))
    assert [a for _, a in sess.acts] == ["CLICK", "CLICK"] and len(appr.asked) == 1


def test_batched_actions_wait_behind_the_open_question():
    """A safe action queued after a risky one must not run while the operator is
    still deciding — the question is asked inside the act lock."""
    sess, appr = _Session(_snap(SCREEN)), _Approver(False)
    ctl = _ctl(sess, appr)

    async def batch():
        risky = asyncio.ensure_future(ctl.act_ref(1, Action.click()))
        await asyncio.sleep(0)
        safe = asyncio.ensure_future(ctl.act_ref(2, Action.click()))
        await asyncio.sleep(0.005)                 # operator still deciding
        assert sess.acts == []
        return await risky, await safe

    refused, done = asyncio.run(batch())
    assert refused.startswith("NOT DONE") and len(sess.acts) == 1   # only Wi-Fi ran


def test_approved_action_is_not_retargeted_when_the_screen_moved():
    sess, appr = _Session(_snap(SCREEN), stale=True), _Approver(True)
    ack = asyncio.run(_ctl(sess, appr).act_ref(1, Action.click()))
    assert len(sess.acts) == 1                     # no STALE re-resolve retry
    assert "changed while waiting for approval" in ack


def test_no_approver_refuses_what_needs_review():
    sess = _Session(_snap(SCREEN))
    ack = asyncio.run(_ctl(sess, None).act_ref(1, Action.click()))
    assert ack.startswith("NOT DONE") and sess.acts == []


def test_operator_commands_bypass_the_gate():
    sess, appr = _Session(_snap(SCREEN)), _Approver()
    ctl = _ctl(sess, appr)
    asyncio.run(ctl.act_ref(1, Action.click(), review=False))
    asyncio.run(ctl.global_action("BACK", review=False))
    assert appr.asked == [] and len(sess.acts) == 2


def test_raw_gesture_on_a_risky_control_is_reviewed():
    sess, appr = _Session(_snap(SCREEN)), _Approver(False)
    ack = asyncio.run(_ctl(sess, appr).gesture([[50, 50]], 60))
    assert ack.startswith("NOT DONE") and sess.acts == []
    assert appr.asked and "Send" in appr.asked[0]


# --- config -----------------------------------------------------------------------

def test_config_approval_block(tmp_path):
    from a11y import config

    def load(block):
        (tmp_path / "a11y-bridge.yaml").write_text(
            "listen: {unsafe_no_auth: true}\n" + block)
        return config.load(str(tmp_path))

    c = load("")
    assert (c.approval_mode, c.approval_timeout_s, c.approval_extra_words) == ("risky", 120.0, [])
    c = load("approval: {mode: all, timeout_s: 30, extra_words: [archive]}\n")
    assert (c.approval_mode, c.approval_timeout_s, c.approval_extra_words) == ("all", 30.0, ["archive"])
    with pytest.raises(ValueError):
        load("approval: {mode: maybe}\n")


def test_approved_raw_tap_is_rechecked_against_a_fresh_look():
    """A raw tap has no ref for the device to STALE-check, so after approval the
    controller looks again and refuses if the control under the point changed."""
    sess = _Session(_snap(SCREEN))

    class _ScreenMovesWhileAsking(_Approver):
        async def request(self, review):
            sess.current_snapshot = _snap([btn(9, "Pay $500", bounds=(0, 0, 100, 100))], 6)
            return Decision(True)

    ack = asyncio.run(_ctl(sess, _ScreenMovesWhileAsking()).gesture([[50, 50]], 60))
    assert sess.acts == [] and "changed while waiting for approval" in ack

    sess2 = _Session(_snap(SCREEN))
    ack = asyncio.run(_ctl(sess2, _Approver(True)).gesture([[50, 50]], 60))
    assert len(sess2.acts) == 1 and "NOT DONE" not in ack
