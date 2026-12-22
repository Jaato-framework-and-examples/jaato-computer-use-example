"""The device operator in the app: the repository controller's agent (agent/a11y, copied in),
its model the GPU engine (profile operator, set mali-g720), its device the app's own
accessibility service (in-app channel). Run by jaato_worker.js (jaato.html?script=agent_session.py).

Derived from controller/run_controller.py's run(), with the console, the WebSocket device
registry and device selection removed: the one device is connected at start, as
connect_device did (controller, first observation, screen_* tools). Each task the operator
types on the page runs as one jaato session (jaato #2796 refuses a session's second turn on
this small context); its first message carries the task and the current screen.
The tool handlers are the controller's async ones, made synchronous with run_sync (jaato's
in-process executor calls handlers without awaiting them; web/runsync_check.py).
"""
import os
import sys
import time
import traceback

sys.path[:0] = ["/shims", "/src", "/agent"]
os.chdir("/ws")
os.environ["JAATO_PROFILE_SET"] = "mali-g720"
import wasm_http  # noqa: E402,F401
import wasm_threads  # noqa: E402,F401
import js  # noqa: E402
from pyodide.ffi import run_sync  # noqa: E402
from jaato_embedded.client import InProcessClient  # noqa: E402

from a11y import annotate, config, redact  # noqa: E402
from a11y.approval import RiskPolicy  # noqa: E402
from a11y.approval_overlay import OverlayApprovalBroker  # noqa: E402
from a11y.audit import AuditLog  # noqa: E402
from a11y.controller import Controller  # noqa: E402
from a11y.host_tools import build_tools  # noqa: E402
from a11y.local_session import DeviceSession  # noqa: E402

AGENT_DIR = "/agent"  # a11y-bridge.yaml, the copied package
PROFILE, PERSONA = "operator", "a11y-operator"
OWN_PACKAGE = "com.jaato.maliengine"  # never in scope (the copied CommandRouter strips it)


def emit(text: str) -> None:
    print(text, flush=True)


def synchronous(spec: dict) -> dict:
    """A controller tool spec whose async handler blocks with run_sync, for jaato's
    in-process executor. The controller's own approval policy gates risky actions, so the
    framework's permission prompt is not asked as well (auto_approve)."""
    handler = spec["handler"]
    return dict(spec, handler=lambda args: run_sync(handler(args)), auto_approve=True)


async def device_session(timeout_s: float = 600.0) -> DeviceSession:
    """The app's accessibility service, once it says hello (switched on, control allowed)."""
    import asyncio
    hello = await asyncio.wait_for(js.deviceConnect(), timeout_s)
    return DeviceSession(hello.to_py())


def pinned_scope():
    """Apps pinned for this page (&scope=pkg,pkg in its address): only they can be read or acted on,
    instead of following whichever app is in front. None: a11y-bridge.yaml's package_scope."""
    params = dict(p.split("=", 1) for p in str(js.location.search).lstrip("?").split("&") if "=" in p)
    raw = params.get("scope")
    return [js.decodeURIComponent(x).strip() for x in raw.split(",") if x.strip()] if raw else None


async def main() -> None:
    cfg = config.load(AGENT_DIR, scope_override=pinned_scope())
    policy = RiskPolicy(cfg.approval_mode, cfg.approval_extra_words)
    labels = redact.build(cfg.label_detector, cfg.label_categories, AGENT_DIR)
    approvals = OverlayApprovalBroker(emit, timeout_s=cfg.approval_timeout_s)
    emit(f"[redaction] {labels.describe()}")
    emit("[device] waiting for the accessibility service (Settings > Accessibility > Mali engine device control)")
    session = await device_session()
    audit = AuditLog("/ws/.jaato/logs/a11y-audit.jsonl", device_id=session.device_id)
    follow_foreground = not cfg.package_scope

    async def reacquire(reason):
        # The service said bye (Stop control, or it restarted): wait for its next hello.
        emit("[device] control stopped — waiting for it to be allowed again…" if reason == "user_disconnect"
             else "[device] service gone — waiting for it to come back…")
        return await device_session()

    controller = Controller(session, audit, cfg.package_scope, cfg.screenshot_defaults, cfg.redaction,
                            cfg.settle_ceiling_s, follow_foreground=follow_foreground, reacquire=reacquire,
                            labels=labels, policy=policy, approver=approvals)
    controller.consent_timeout_s = cfg.approval_timeout_s
    if cfg.package_scope:
        emit(f"[device] pinned scope {cfg.package_scope}: approve them on the tablet")
    await controller.configure()
    tools = [synchronous(t) for t in build_tools(controller)]
    guide = open(os.path.join(AGENT_DIR, "a11y", "guides", f"{controller.platform}.md")).read()
    emit(f"[device] connected ({controller.platform}; scope "
         f"{'follow-foreground' if follow_foreground else cfg.package_scope}; approval {policy.mode}; "
         f"{len(tools)} tools)")
    while True:
        # Open the task's session first, then ask for the task: "ready" means the session exists.
        try:
            async with InProcessClient.session(profile=PROFILE, agent=PERSONA, workspace_path="/ws",
                                               config_root="/ws/.jaato", env_file=None,
                                               client_tools=tools) as s:
                emit("[ready] type a task on the page")
                task = str(await js.nextTask())
                emit(f"you> {task}")
                t = time.time()
                front = (await controller._session.request("windows")).get("foregroundPkg")
                if front == OWN_PACKAGE:
                    # The operator typed the task in this app, which is never in the model's scope.
                    screen = (f"pkg={OWN_PACKAGE}: the Mali engine app, where the operator typed this, is in "
                              "front. Its screen is hidden from you; looking again or waiting will not change that. "
                              "If the task needs the tablet, go to the Home screen first; otherwise just reply.")
                else:
                    await controller.first_observation()
                    screen = annotate.tree_text(controller.pending_observation, labels)
                if controller.consent_note:
                    screen = f"{screen}\n{controller.consent_note}"
                reply = await s.ask(f"{task}\n\n{guide}\n\nCurrent screen:\n{screen}")
                emit(f"agent> {reply}")
                emit(f"[task] {time.time() - t:.1f} s")
        except BaseException as e:
            emit(f"[error] {type(e).__name__}: {e}")
            emit("".join(traceback.format_exception(e)[-8:]))

try:
    await main()  # noqa: F704 - top-level await (runPythonAsync)
except BaseException as e:
    emit(f"[fatal] {type(e).__name__}: {e}")
    emit("".join(traceback.format_exception(e)[-10:]))
