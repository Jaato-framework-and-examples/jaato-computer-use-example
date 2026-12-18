"""--dump-steps (a11y/stepdump.py) and tools/time_model.py: a step is saved
exactly as the model gets it, and the timing script replays it against an
OpenAI-compatible server and measures it."""
import importlib.util
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from a11y.device_session import Observation
from a11y.host_tools import screen_result
from a11y.protocol import Node, Snapshot
from a11y.redact import LabelRedactor
from a11y.stepdump import StepDump

_TM = Path(__file__).resolve().parents[2] / "tools" / "time_model.py"
_spec = importlib.util.spec_from_file_location("time_model", _TM)
time_model = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(time_model)


def _obs():
    buf = io.BytesIO()
    Image.new("RGB", (100, 200), "white").save(buf, format="PNG")
    snap = Snapshot(version=4, pkg="com.android.settings", activity=None,
                    screen={"width": 100, "height": 200},
                    nodes=[Node(1, "TextView", [0, 0, 100, 20], ["clickable"], text="Wi-Fi"),
                           Node(2, "TextView", [0, 30, 100, 50], [], text="me@example.com")])
    return Observation(snapshot=snap, image=buf.getvalue())


def _dump(tmp_path):
    ctl = SimpleNamespace(platform="android", labels=LabelRedactor(),
                          pending_observation=_obs(), step_dump=StepDump(str(tmp_path / "steps")))
    return ctl, screen_result(ctl, "CLICK on ref 1 -> settled(quiet) v4")


# --- the dump -----------------------------------------------------------------

def test_a_step_is_saved_as_the_model_gets_it(tmp_path):
    _, result = _dump(tmp_path)
    step = tmp_path / "steps" / "step-001"
    assert (step / "result.txt").read_text() == result["result"]      # as sent
    assert "[redacted:email]" in result["result"]                     # after redaction
    import base64
    assert (step / "screen.png").read_bytes() == base64.b64decode(result["image_data"])
    system = (step / "system.txt").read_text()
    assert "screen_tap" in system and "screen_back" in system          # persona + android guide
    tools = json.loads((step / "tools.json").read_text())
    names = {t["function"]["name"] for t in tools}
    assert {"screen_tap", "screen_back"} <= names and "handler" not in json.dumps(tools)
    meta = json.loads((step / "meta.json").read_text())
    assert (meta["platform"], meta["pkg"], meta["nodes"]) == ("android", "com.android.settings", 2)


def test_steps_are_numbered_and_resume_after_existing(tmp_path):
    ctl, _ = _dump(tmp_path)
    screen_result(ctl, "again")
    assert StepDump(str(tmp_path / "steps"))._next == 3
    assert sorted(p.name for p in (tmp_path / "steps").iterdir()) == ["step-001", "step-002"]


def test_a_failing_dump_does_not_break_the_turn(tmp_path):
    class Broken:
        def record(self, **_):
            raise OSError("disk full")
    ctl = SimpleNamespace(platform="android", labels=LabelRedactor(),
                          pending_observation=_obs(), step_dump=Broken())
    assert "image_data" in screen_result(ctl, "ok")


# --- the request ------------------------------------------------------------------

def test_request_shape_and_salt_placement(tmp_path):
    _dump(tmp_path)
    step = time_model.load_step(tmp_path / "steps" / "step-001")
    cold = time_model.build_request(step, model="m", task="do it", max_tokens=64, image=True,
                                    tools=True, salt="s1", salt_at="start")
    sys_msg, task, last = cold["messages"]
    assert sys_msg["content"].startswith("[s1]\n") and task["content"] == "do it"
    assert last["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert cold["tools"] and cold["stream_options"] == {"include_usage": True}
    warm = time_model.build_request(step, model="m", task="t", max_tokens=64, image=False,
                                    tools=False, salt="s2", salt_at="step")
    assert not warm["messages"][0]["content"].startswith("[")       # prefix reusable
    assert warm["messages"][2]["content"].startswith("[s2]\n") and "tools" not in warm


# --- end to end against a fake llama.cpp-style server -----------------------------

class _Server:
    def __init__(self):
        self.bodies = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.bodies.append(body)
                if not body.get("stream"):
                    data = json.dumps({"choices": [{"message": {"content": "."}}]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                call = {"index": 0, "id": "c", "type": "function",
                        "function": {"name": "screen_tap", "arguments": '{"ref": 1}'}}
                for chunk in (
                    {"choices": [{"delta": {"tool_calls": [call]}}]},
                    {"choices": [{"delta": {"content": " ok"}}]},
                    {"choices": [], "usage": {"prompt_tokens": 1500, "completion_tokens": 12},
                     "timings": {"prompt_n": 1500, "prompt_ms": 3000.0, "prompt_per_second": 500.0,
                                 "predicted_n": 12, "predicted_ms": 600.0,
                                 "predicted_per_second": 20.0}},
                ):
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()


@pytest.fixture
def server():
    s = _Server()
    yield s
    s.httpd.shutdown()


def test_replays_and_measures_both_modes(tmp_path, server, capsys):
    _dump(tmp_path)
    out = tmp_path / "runs.jsonl"
    rc = time_model.main([str(tmp_path / "steps"), "--url", server.url, "--runs", "2",
                          "--json", str(out)])
    assert rc == 0
    text = capsys.readouterr().out
    assert "read 1500 tok in 3.00 s (500 tok/s, server)" in text
    assert "wrote 12 tok at 20.0 tok/s" in text and "-> screen_tap" in text
    assert "cold: step" in text and "warm: step" in text
    # 2 cold + 1 warm priming + 2 warm requests; every measured prompt distinct.
    streamed = [b for b in server.bodies if b.get("stream")]
    assert len(server.bodies) == 5 and len(streamed) == 4
    assert len({json.dumps(b["messages"]) for b in streamed}) == 4
    priming = [b for b in server.bodies if not b.get("stream")][0]
    assert len(priming["messages"]) == 2 and priming["max_tokens"] == 1
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["mode"] for r in rows] == ["cold", "cold", "warm", "warm"]
    assert rows[0]["server"]["prompt_per_second"] == 500.0


def test_unreachable_server_reports_and_fails(tmp_path, capsys):
    _dump(tmp_path)
    rc = time_model.main([str(tmp_path / "steps"), "--url", "http://127.0.0.1:9/v1",
                          "--mode", "cold", "--runs", "1", "--timeout", "2"])
    assert rc == 1 and "run 1:" in capsys.readouterr().out


def test_no_steps_is_an_error(tmp_path):
    assert time_model.main([str(tmp_path), "--url", "http://x/v1"]) == 2
