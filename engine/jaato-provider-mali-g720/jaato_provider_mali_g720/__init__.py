"""jaato model provider for the GPU engine in engine/app (Mali-G720, Vulkan).

Runs in Pyodide in the app's WebView worker. ``complete()`` renders Qwen2.5's
chat template, tokenizes with tiktoken, and blocks on the engine through
``pyodide.ffi.run_sync`` (JSPI) on the worker's ``engineGenerate`` promise
(engine/app/web/engine_client.js). Tools go in Qwen's "# Tools" system section
under jaato's wire ids; the reply's <tool_call> blocks become function calls.
"""
PLUGIN_KIND = "model_provider"
PLUGIN_TIER = "daemon"

from .provider import MODEL, MaliG720Provider, create_provider  # noqa: E402

__all__ = ["MaliG720Provider", "create_provider", "MODEL", "PLUGIN_KIND", "PLUGIN_TIER"]
