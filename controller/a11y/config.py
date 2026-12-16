"""Load the device-facing bridge config (``a11y-bridge.yaml`` at the workspace root).

This is the controller's OWN config (listener host/port/token, package scope,
screenshot and redaction policy, loop bounds) — read only here, never by the jaato
daemon, so it lives at the workspace root, not in the framework's ``.jaato/`` (which
holds only daemon-consumed assets: profiles, agents). Distinct from the jaato
*profile* that selects the LLM provider/model. Validation is fail-loud: a missing
auth choice or an empty package scope is an error, never a silent permissive default.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import yaml

from .approval import MODES as APPROVAL_MODES
from .redact import DEFAULT_CATEGORIES, DETECTORS, LabelRedactor


@dataclass
class BridgeConfig:
    host: str
    port: int
    path: str
    token: Optional[str]
    unsafe_no_auth: bool
    package_scope: List[str]
    screenshot_defaults: dict
    redaction: dict
    max_steps: int
    settle_ceiling_s: float
    max_idle_turns: int
    # Run simple exact operator commands (scroll / back / tap <label> …) locally,
    # without a model round-trip (a11y/fastpath.py).
    fast_path: bool = True
    # Controller-side label redaction (a11y/redact.py): which detector decides
    # what on-screen text is sensitive (auto | premium | patterns | off), and the
    # built-in pattern categories. Built at startup by ``redact.build`` (premium
    # loads a spaCy model, so not here). Not part of the wire ``redaction`` dict.
    label_detector: str = "auto"
    label_categories: tuple = DEFAULT_CATEGORIES
    # Human approval for risky model actions (a11y/approval.py).
    approval_mode: str = "risky"
    approval_timeout_s: float = 120.0
    approval_extra_words: List[str] = field(default_factory=list)

    @property
    def listen_url(self) -> str:
        shown = self.host if self.host != "0.0.0.0" else "<this-host>"
        return f"ws://{shown}:{self.port}{self.path}"


def _resolve_token(listen: dict) -> tuple[Optional[str], bool]:
    """Resolve the bearer token from the config, fail-loud on an unset auth
    choice. Exactly one of token / token_env / unsafe_no_auth must be provided."""
    unsafe = bool(listen.get("unsafe_no_auth", False))
    token = listen.get("token")
    token_env = listen.get("token_env")
    if token_env:
        token = os.environ.get(token_env)
        if not token:
            raise ValueError(
                f"listen.token_env={token_env!r} is set but that env var is empty")
    chosen = [x for x in (token, unsafe) if x]
    if not chosen:
        raise ValueError(
            "listen auth unset: provide one of token / token_env / unsafe_no_auth")
    if token and unsafe:
        raise ValueError("listen: token and unsafe_no_auth are mutually exclusive")
    return token, unsafe


def load(workspace: str, scope_override: Optional[List[str]] = None) -> BridgeConfig:
    """Load + validate the config from ``<workspace>/a11y-bridge.yaml``.

    ``scope_override`` (from the CLI) replaces the file's ``device.package_scope``.
    A non-empty scope PINS authority to those packages; an empty scope selects
    follow-the-foreground, where the controller learns the on-screen package
    after connect and auto-re-scopes (01 §13.3).
    """
    cfg_path = Path(workspace) / "a11y-bridge.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"missing bridge config: {cfg_path}")
    raw = yaml.safe_load(cfg_path.read_text()) or {}

    listen = raw.get("listen", {})
    token, unsafe = _resolve_token(listen)

    device = raw.get("device", {})
    scope = scope_override if scope_override is not None else list(device.get("package_scope", []))
    # An empty scope is valid: the controller runs follow-the-foreground — it
    # learns the on-screen package after connect and auto-re-scopes as the
    # foreground app changes. A non-empty scope PINS authority to those
    # packages (no auto-follow). 01 §13.3.

    shot = raw.get("screenshot", {})
    screenshot_defaults = {
        "format": shot.get("format", "png"),
        "quality": int(shot.get("quality", 80)),
        "maxDimension": int(shot.get("max_dimension", 1280)),
        "crop": shot.get("crop"),
    }
    red = raw.get("redaction", {})
    redaction = {
        "maskPasswordNodes": bool(red.get("mask_password_nodes", True)),
        "extraMaskSelectors": list(red.get("extra_mask_selectors", [])),
    }
    # ``redaction.detector`` picks who decides what on-screen text is sensitive;
    # ``redaction.labels`` are the built-in pattern categories (used without
    # jaato-premium). Omitted -> the defaults; labels [] -> patterns find nothing.
    # Unknown values are config errors (fail loud).
    label_detector = str(red.get("detector", "auto"))
    if label_detector not in DETECTORS:
        raise ValueError(f"redaction.detector={label_detector!r}; expected one of "
                         f"{list(DETECTORS)}")
    labels = red.get("labels")
    label_categories = LabelRedactor(
        DEFAULT_CATEGORIES if labels is None else list(labels)).categories
    appr = raw.get("approval", {}) or {}
    approval_mode = str(appr.get("mode", "risky"))
    if approval_mode not in APPROVAL_MODES:
        raise ValueError(f"approval.mode={approval_mode!r}; expected one of "
                         f"{list(APPROVAL_MODES)}")
    loop = raw.get("loop", {})
    return BridgeConfig(
        host=listen.get("host", "0.0.0.0"),
        port=int(listen.get("port", 8765)),
        path=listen.get("path", "/a11y"),
        token=token,
        unsafe_no_auth=unsafe,
        package_scope=scope,
        screenshot_defaults=screenshot_defaults,
        redaction=redaction,
        max_steps=int(loop.get("max_steps", 40)),
        settle_ceiling_s=float(loop.get("settle_ceiling_s", 12)),
        max_idle_turns=int(loop.get("max_idle_turns", 2)),
        fast_path=bool(loop.get("fast_path", True)),
        label_detector=label_detector,
        label_categories=label_categories,
        approval_mode=approval_mode,
        approval_timeout_s=float(appr.get("timeout_s", 120)),
        approval_extra_words=[str(w) for w in appr.get("extra_words", [])],
    )
