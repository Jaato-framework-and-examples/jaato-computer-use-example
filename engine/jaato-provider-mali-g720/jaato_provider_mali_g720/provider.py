"""MaliG720Provider: jaato's model provider contract over the GPU engine.

Derived from jaato's echo provider (lifecycle, history serialization and
capability methods); ``complete()`` runs Qwen2.5-3B-Instruct on the engine.

Configuration (``ProviderConfig.extra``, the profile's ``plugin_configs.mali_g720``):
    tokenizer:           path of Qwen2.5's tokenizer.json in the Pyodide file system
    max_new_tokens:      the most tokens one completion may generate
    temperature, top_k, top_p, repetition_penalty:  how tokens are chosen (Qwen2.5's
                         generation_config.json: 0.7, 20, 0.8, 1.05; temperature 0 = greedy)
    seed:                the n-th completion of a session draws with seed + n
All are required. The context size is the engine's own (the app sets it).
"""

import json
import logging
from typing import Any, Dict, List, Optional, Set

from jaato_server.shared.plugins.model_provider._openai_compat.converters import tool_schema_to_openai
from jaato_server.shared.plugins.model_provider._text_tool_calls import Dialect, ParsedMarkup, rewrite_text_tool_calls
from jaato_server.shared.plugins.model_provider.base import ModalityCapabilityMixin, ProviderConfig
from jaato_server.shared.tool_id_map import name_to_id
from jaato_sdk.plugins.model_provider.types import (
    CancelToken,
    FinishReason,
    FunctionCall,
    Message,
    Part,
    ProviderResponse,
    Role,
    ThinkingConfig,
    TokenUsage,
    ToolResult,
    ToolSchema,
    TurnResult,
    render_result_for_model,
)

from . import chat, engine, qwen_tools
from .tokenizer import QwenTokenizer

logger = logging.getLogger(__name__)

# The one model the engine runs (export_q8.py's format of Qwen2.5-3B-Instruct).
MODEL = "qwen2.5-3b-instruct-q8"
# Token-choice settings, in the engine's order (engine.h engine_sampling).
SAMPLING_KEYS = ("temperature", "top_k", "top_p", "repetition_penalty", "seed")


def _parse_qwen(text: str):
    r = qwen_tools.parse(text)
    return None if r is None else ParsedMarkup(before=r[0], after=r[1], calls=r[2])


# Qwen2.5's tool calls are text (<tool_call> blocks): read with jaato's own
# rewrite_text_tool_calls, so its rules hold (offered tools only, by wire id;
# all or nothing).
QWEN_TOOL_CALLS = Dialect(name="qwen2.5", markers=qwen_tools.MARKERS, parse=_parse_qwen)


# ==================== History serialization ====================
# Standard Message JSON round-trip,.
# (Copied from jaato's echo provider.)

def _serialize_message(message: Message) -> Dict[str, Any]:
    """Serialize a Message to a JSON-safe dict (text / call / response parts)."""
    parts: List[Dict[str, Any]] = []
    for part in message.parts:
        if part.text is not None:
            parts.append({"type": "text", "text": part.text})
        elif part.function_call is not None:
            fc = part.function_call
            parts.append({
                "type": "function_call",
                "id": fc.id,
                "name": fc.name,
                "args": fc.args,
            })
        elif part.function_response is not None:
            fr = part.function_response
            parts.append({
                "type": "function_response",
                "call_id": fr.call_id,
                "name": fr.name,
                "result": fr.result,
                "is_error": fr.is_error,
            })
    return {"role": message.role.value, "parts": parts}


def _deserialize_message(data: Dict[str, Any]) -> Message:
    """Deserialize a dict produced by :func:`_serialize_message` to a Message."""
    parts: List[Part] = []
    for p in data.get("parts", []):
        ptype = p.get("type")
        if ptype == "text":
            parts.append(Part(text=p["text"]))
        elif ptype == "function_call":
            parts.append(Part(function_call=FunctionCall(
                id=p.get("id", ""),
                name=p["name"],
                args=p.get("args", {}),
            )))
        elif ptype == "function_response":
            parts.append(Part(function_response=ToolResult(
                call_id=p.get("call_id", ""),
                name=p.get("name", ""),
                result=p.get("result"),
                is_error=p.get("is_error", False),
            )))
    return Message(role=Role(data["role"]), parts=parts)


class MaliG720Provider(ModalityCapabilityMixin):
    """Qwen2.5-3B-Instruct (8-bit) on the Mali-G720 GPU engine."""

    def __init__(self):
        self._model_name: Optional[str] = None
        self._connected = False
        self._tok: Optional[QwenTokenizer] = None
        self._max_new: Optional[int] = None
        self._ctx: Optional[int] = None
        self._stop: List[int] = []
        self._last_usage = TokenUsage(reported=False)

    @property
    def name(self) -> str:
        return "mali_g720"

    # ==================== Lifecycle ====================

    def initialize(self, config: Optional[ProviderConfig] = None) -> None:
        """Reads ``tokenizer`` and ``max_new_tokens`` from ``config.extra`` (both required)."""
        extra = (config or ProviderConfig()).extra
        missing = [k for k in ("tokenizer", "max_new_tokens") + SAMPLING_KEYS if k not in extra]
        if missing:
            raise ValueError(f"mali_g720: plugin_configs.mali_g720 needs {missing}")
        self._tok = QwenTokenizer(extra["tokenizer"])
        self._max_new = int(extra["max_new_tokens"])
        self._stop = [self._tok.special["<|im_end|>"], self._tok.special["<|endoftext|>"]]
        self._sampling = [float(extra[k]) for k in SAMPLING_KEYS]  # the seed is the last
        self._calls = 0

    def verify_auth(self, allow_interactive: bool = False, on_message=None,
                    config: Optional[ProviderConfig] = None) -> bool:
        """No credentials: the model runs on this device."""
        return True

    def shutdown(self) -> None:
        self._connected = False

    def get_auth_info(self) -> str:
        return "none (on-device GPU engine)"

    # ==================== Connection ====================

    def connect(self, model: str, *, skip_model_test: bool = False) -> None:
        """Opens the engine (loads the weights once per page)."""
        if model != MODEL:
            raise ValueError(f"mali_g720: the engine runs {MODEL!r}, not {model!r}")
        self._ctx = engine.open_engine()
        self._model_name = model
        self._connected = True

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def model_name(self) -> Optional[str]:
        return self._model_name

    def list_models(self, prefix: Optional[str] = None) -> List[str]:
        return [m for m in [MODEL] if not prefix or m.startswith(prefix)]

    # ==================== Completion ====================

    def complete(
        self,
        messages: List[Message],
        system_instruction: Optional[str] = None,
        tools: Optional[List[ToolSchema]] = None,
        *,
        response_schema: Optional[Dict[str, Any]] = None,
        cancel_token: Optional[CancelToken] = None,
        on_chunk=None,
        on_usage_update=None,
        on_function_call=None,
        on_thinking=None,
        tool_choice: Optional[Dict[str, Any]] = None,
    ) -> TurnResult:
        """Renders the conversation (and tools) with Qwen's chat template, generates, and reads
        the reply's <tool_call> blocks into function calls."""
        if response_schema:
            raise NotImplementedError("mali_g720: structured output is not supported")
        wire_tools = [tool_schema_to_openai(t) for t in tools] if tools else None  # names as jaato's wire ids
        ids = self._tok.encode(chat.render(system_instruction, self._chat_messages(messages), wire_tools))
        if len(ids) + self._max_new > self._ctx:
            raise ValueError(f"mali_g720: prompt {len(ids)} + {self._max_new} new tokens exceed the engine's "
                             f"context of {self._ctx}")
        sampling = self._sampling[:-1] + [self._sampling[-1] + self._calls]
        self._calls += 1
        new, prompt_ms, gen_ms, reused, passes = engine.generate(ids, self._max_new, self._stop, sampling)
        stopped = bool(new) and new[-1] in self._stop
        text = self._tok.decode(new[:-1] if stopped else new)
        logger.info("mali_g720: %d prompt tokens (%d reused) in %.0f ms, %d new in %d passes, %.0f ms", len(ids),
                    reused, prompt_ms, len(new), passes, gen_ms)
        self._last_usage = TokenUsage(prompt_tokens=len(ids), output_tokens=len(new),
                                      total_tokens=len(ids) + len(new))
        response = ProviderResponse(parts=[Part.from_text(text)], usage=self._last_usage,
                                    finish_reason=FinishReason.STOP if stopped else FinishReason.MAX_TOKENS)
        response, _ = rewrite_text_tool_calls(response, dialects=(QWEN_TOOL_CALLS,), tools=tools,
                                              call_id_prefix="mali_g720")
        if on_chunk and response.get_text():
            on_chunk(response.get_text())
        if on_function_call:
            for call in response.get_function_calls():
                on_function_call(call)
        return TurnResult.from_provider_response(response)

    @staticmethod
    def _chat_messages(messages: List[Message]) -> List[Dict[str, Any]]:
        """jaato's history as the chat template's messages: calls by wire id, results as jaato renders them."""
        out: List[Dict[str, Any]] = []
        for m in messages:
            calls = [p.function_call for p in m.parts if p.function_call]
            results = [p.function_response for p in m.parts if p.function_response]
            if results:
                for r in results:
                    out.append({"role": "tool", "content": render_result_for_model(
                        r.result, r.model_suffix, untrusted=r.untrusted, untrusted_source=r.untrusted_source)})
                if m.text:
                    out.append({"role": "user", "content": m.text})
            elif m.role == Role.MODEL:
                out.append({"role": "assistant", "content": m.text or "",
                            "tool_calls": [{"name": name_to_id(c.name), "arguments": c.args} for c in calls]})
            else:
                out.append({"role": "user", "content": m.text or ""})
        return out

    # ==================== Token Management ====================

    def count_tokens(self, content: str) -> int:
        """Exact: Qwen's tokenizer."""
        return len(self._tok.encode(content)) if content else 0

    def get_context_limit(self) -> int:
        return self._ctx

    def get_max_output_tokens(self) -> int:
        """The cap every request carries; jaato reserves it out of the context window."""
        return self._max_new

    def get_token_usage(self) -> TokenUsage:
        return self._last_usage

    # ==================== Serialization ====================

    def serialize_history(self, history: List[Message]) -> str:
        return json.dumps([_serialize_message(m) for m in history])

    def deserialize_history(self, data: str) -> List[Message]:
        return [_deserialize_message(m) for m in json.loads(data)]

    # ==================== Capabilities ====================

    def supports_structured_output(self) -> bool:
        return False

    def supports_streaming(self) -> bool:
        return False

    def supports_stop(self) -> bool:
        return False

    def modalities(self, model: Optional[str] = None) -> Set[str]:
        return {"text"}

    def set_agent_context(self, agent_type: str = "main", agent_name: Optional[str] = None,
                          agent_id: str = "main") -> None:
        return None

    def supports_thinking(self) -> bool:
        return False

    def set_thinking_config(self, config: ThinkingConfig) -> None:
        return None

    def classify_error(self, exc: Exception) -> Optional[Dict[str, bool]]:
        return None

    def get_retry_after(self, exc: Exception) -> Optional[float]:
        return None


def create_provider() -> MaliG720Provider:
    """Factory for plugin discovery (entry point jaato.model_providers: mali_g720)."""
    return MaliG720Provider()
