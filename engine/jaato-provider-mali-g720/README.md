# jaato-provider-mali-g720

A jaato model provider plugin (entry point `jaato.model_providers`: `mali_g720`)
whose model is **Qwen2.5-3B-Instruct, 8-bit, on the tablet's Mali-G720 GPU**
(Vulkan; `../bench`, `../app`). It runs in Pyodide inside the app's WebView
worker: `complete()` renders Qwen2.5's chat template, tokenizes with tiktoken,
and blocks on the engine with `pyodide.ffi.run_sync` (JSPI) over the worker's
`engineGenerate` promise. jaato itself is unmodified.

```python
InProcessClient.session(provider="mali_g720", model="qwen2.5-3b-instruct-q8",
    plugin_configs={"mali_g720": {"tokenizer": "/models/tokenizer.json", "max_new_tokens": 256}}, ...)
```

Both settings are required; the context size comes from the engine (the app's
`CTX`, 4096). Greedy decoding, text only: tool calls are not implemented yet and
are refused (`NotImplementedError`), never dropped.

| File | What it is |
|---|---|
| `jaato_provider_mali_g720/provider.py` | the provider (lifecycle, history serialization and capability methods from jaato's echo provider) |
| `jaato_provider_mali_g720/tokenizer.py` | Qwen2.5's byte-level BPE on tiktoken (shipped compiled by Pyodide) |
| `jaato_provider_mali_g720/chat.py` | Qwen2.5's chat template for text turns |
| `jaato_provider_mali_g720/engine.py` | `open_engine()` / `generate()`: the worker's promises, blocked on with `run_sync` |
| `tools/check_tokenizer.py` | compares the tokenizer with Hugging Face `tokenizers` |

## Checks

- **Tokenizer**: the same ids as `tokenizers` on six texts (2542, 1931, 6717,
  341, 37 and 59 tokens: agent steps, a README, accents, CJK, emoji, CRLF, tabs,
  runs of spaces), and decoding gives each text back.
- **Chat template**: identical to Qwen2.5's own Jinja template
  (`tokenizer_config.json`, rendered with jinja2) without a system message, with
  several turns, and with an empty system message.
- **In the app** (`../app/web/jaato.html`): jaato discovers the plugin from the
  wheel's entry point, opens a session with it, and counts tokens with its
  tokenizer. The first turn then stops at jaato's pre-flight check: with
  `plugins=[]` (and base instructions suppressed) the session still carries
  9143 tokens of plugin instructions and tools (notebook 5165, todo 1398,
  file_edit 1083, memory 729, clarification 623, courier 145) against the
  engine's 4096-token context. jaato's code says an explicit plugin list should
  wire only those plugins plus introspection; why these six are counted is not
  established yet.
