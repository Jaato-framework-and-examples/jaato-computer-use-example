"""In-app device session: :class:`DeviceSession` over the Mali engine app's device channel.

Derived from ``device_session.py`` (controller/), with the WebSocket listener, binary
framing and background pump removed: the device half (android-bridge's service) runs in
the same app and is reached through ``device_client.js`` in this Pyodide worker
(``deviceRequest``, the in-app LocalChannel). The classes, method signatures and per-verb
timeouts are the original's, so ``controller.py`` and ``host_tools.py`` use it unchanged.

No background pump: a tool handler blocks the Python stack (``pyodide.ffi.run_sync``), so
events are queued on the JavaScript side instead — ``settled`` events wait in
``device_client.js`` until :meth:`await_settled` takes the next (the original's
``asyncio.Queue``), and ``bye`` is read from ``deviceState()``. There is one device, so no
registry and no ``window_changed`` callback (the original passed it to device selection).
The model reads text only, so :meth:`observe` returns no image.
"""

import asyncio
import logging
from dataclasses import dataclass
from typing import List, Optional

import js
from pyodide.ffi import JsException, to_js

from .protocol import Action, Selector, SettleConfig, Snapshot, configure_args
from .wire import DeviceError, ErrorCode

log = logging.getLogger("a11y.session")


@dataclass
class Observation:
    """A tree (``image`` is always ``None`` here: the model reads text only)."""

    snapshot: Snapshot
    image: Optional[bytes] = None

    @property
    def version(self) -> int:
        return self.snapshot.version


@dataclass
class Settled:
    """A decoded ``settled`` event (01 §6.2)."""

    reason: str  # "quiet" | "timeout"
    version: int
    pkg: str
    has_bundled_screenshot: bool = False


def _py(obj):
    """A JavaScript value from device_client.js as plain Python (dicts / lists)."""
    return obj.to_py() if hasattr(obj, "to_py") else obj


def _device_error(exc: JsException) -> DeviceError:
    """device_client.js rejects with Error("CODE: message") and .code (01 §7)."""
    code = getattr(exc.js_error, "code", None) if hasattr(exc, "js_error") else None
    msg = str(exc)
    if code:
        msg = msg.split(": ", 1)[-1]
    return DeviceError(code or ErrorCode.INTERNAL, msg)


class DeviceSession:
    """Request/response over the in-app channel (``device_client.js``)."""

    #: Per-verb response timeouts (seconds), as the original.
    _VERB_TIMEOUT = {"observe": 15.0, "screenshot": 15.0, "configure": 10.0,
                     "act": 10.0, "ping": 5.0, "waitForSettle": 30.0, "cancel": 5.0}

    def __init__(self, hello: dict) -> None:
        self.hello = hello
        self.device_id: str = hello.get("deviceId", "unknown")
        self.capabilities: dict = hello.get("capabilities", {})
        self.screen: dict = hello.get("screen", {})
        self.platform: str = hello.get("platform", "")
        self.current_snapshot: Optional[Snapshot] = None

    @property
    def alive(self) -> bool:
        """False once a ``bye`` arrived (Stop control, service stopped)."""
        return bool(js.deviceState().alive)

    @property
    def bye_reason(self) -> Optional[str]:
        reason = js.deviceState().byeReason
        return None if reason is None else str(reason)

    async def request(self, verb: str, args: Optional[dict] = None) -> dict:
        """Send a ``req`` and await its ``res`` (01 §3). Raises :class:`DeviceError` on
        ``ok:false``, on a timeout, and when the device is not connected."""
        if not self.alive:
            raise DeviceError(ErrorCode.INTERNAL, "device offline")
        try:
            data = await asyncio.wait_for(
                js.deviceRequest(verb, to_js(args or {}, dict_converter=js.Object.fromEntries)),
                timeout=self._VERB_TIMEOUT.get(verb, 10.0))
        except asyncio.TimeoutError:
            raise DeviceError(ErrorCode.TIMEOUT, f"{verb} timed out")
        except JsException as exc:
            raise _device_error(exc)
        return _py(data) or {}

    async def configure(self, settle: SettleConfig, package_scope: List[str],
                        screenshot_defaults: dict, redaction: dict) -> List[str]:
        """Returns the apps whose consent is pending (the operator is being asked)."""
        data = await self.request("configure", configure_args(
            settle, package_scope, screenshot_defaults, redaction,
            observe_shell=(self.platform == "windows")))
        return list(data.get("pending", []))

    async def await_consent(self, timeout: float) -> Optional[dict]:
        """The operator's decision ({decision: allow|deny, scope}), or None if none came in time."""
        try:
            return _py(await js.deviceWaitEvent("consent", int(timeout * 1000)))
        except JsException:
            return None

    async def observe(self, screenshot: bool = False,
                      screenshot_params: Optional[dict] = None) -> Observation:
        """Snapshot the tree. Text only: ``screenshot`` must stay False here."""
        if screenshot:
            raise ValueError("the in-app session observes text only (the model reads no image)")
        data = await self.request("observe", {"includeScreenshot": False})
        snap = Snapshot.parse(data)
        self.current_snapshot = snap
        return Observation(snapshot=snap)

    async def act(self, selector: Selector, action: Action,
                  settle_override: Optional[SettleConfig] = None) -> dict:
        """Resolve ``selector`` and perform ``action`` (§5.3); the caller awaits
        :meth:`await_settled` next."""
        args = {"target": selector.to_wire()}
        action.merge_into(args)
        if settle_override is not None:
            args["settleOverride"] = settle_override.to_wire()
        return await self.request("act", args)

    async def await_settled(self, timeout: float) -> Settled:
        """The next ``settled`` event (§6.2), queued in device_client.js; raises
        :class:`DeviceError` TIMEOUT so the controller re-observes rather than hanging."""
        try:
            data = _py(await js.deviceWaitSettled(int(timeout * 1000)))
        except JsException:
            raise DeviceError(ErrorCode.TIMEOUT, "settled event not received")
        return Settled(reason=data.get("reason", "quiet"),
                       version=int(data.get("snapshotVersion", 0)), pkg=data.get("pkg", ""),
                       has_bundled_screenshot=bool(data.get("hasBundledScreenshot")))

    async def wait_for_settle(self, settle: Optional[SettleConfig] = None,
                              timeout: float = 30.0) -> Settled:
        """``waitForSettle`` verb (§5.5): run the settle detector without acting."""
        args = {"settle": settle.to_wire()} if settle else {}
        data = await self.request("waitForSettle", args)
        return Settled(reason=data.get("reason", "quiet"),
                       version=int(data.get("snapshotVersion", 0)), pkg=data.get("pkg", ""))

    async def ping(self) -> dict:
        return await self.request("ping")
