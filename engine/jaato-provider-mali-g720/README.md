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
`CTX`, 4096). Greedy decoding. Tools are offered in Qwen's own format (a
"# Tools" section of the system turn, names as jaato's wire ids); the reply's
`<tool_call>` blocks become function calls through jaato's
`rewrite_text_tool_calls` (offered tools only, all or nothing), and results go
back as `<tool_response>` blocks rendered by jaato's `render_result_for_model`.

| File | What it is |
|---|---|
| `jaato_provider_mali_g720/provider.py` | the provider (lifecycle, history serialization and capability methods from jaato's echo provider) |
| `jaato_provider_mali_g720/tokenizer.py` | Qwen2.5's byte-level BPE on tiktoken (shipped compiled by Pyodide) |
| `jaato_provider_mali_g720/chat.py` | Qwen2.5's chat template: turns, tools, tool calls, tool responses |
| `jaato_provider_mali_g720/qwen_tools.py` | reads `<tool_call>` blocks from a reply, all or nothing |
| `jaato_provider_mali_g720/engine.py` | `open_engine()` / `generate()`: the worker's promises, blocked on with `run_sync` |
| `tools/check_tokenizer.py` | compares the tokenizer with Hugging Face `tokenizers` |
| `tools/check_template.py` | compares `chat.render` with Qwen's own Jinja template, and checks `qwen_tools.parse` |

## Checks

- **Tokenizer**: the same ids as `tokenizers` on six texts (2542, 1931, 6717,
  341, 37 and 59 tokens: agent steps, a README, accents, CJK, emoji, CRLF, tabs,
  runs of spaces), and decoding gives each text back.
- **Chat template**: identical to Qwen2.5's own Jinja template
  (`tokenizer_config.json`, rendered with jinja2 and Hugging Face's `tojson`) on
  four conversations: no system message; several turns; tools without a system
  message; a full tool loop (calls with and without text, two calls in one turn,
  consecutive tool results, non-ASCII arguments). The reader takes complete
  calls and refuses cut-off, malformed or non-object ones.
- **In the app** (`../app/web/jaato.html`, jaato 1.3.0rc88 bundle, profile
  `chat` of the set `mali-g720`: `plugins: []`, base instructions suppressed):
  jaato discovers the plugin from the wheel's entry point, opens the session,
  and the **first turn is answered on the tablet's GPU in 24.8 s** (a
  175-token paragraph). No tool schemas reached the provider.
  - A first try without a profile and on the WASM spike's older jaato carried
    9143 tokens of plugins (notebook 5165, todo 1398, file_edit 1083, memory 729,
    clarification 623, courier 145): a session without a profile loads every
    plugin, and the spike branch predates #2183 / #2189.
  - **The second turn is refused** by jaato's pre-flight check: "Payload of 4356
    prompt tokens". jaato's budget counted 18 tokens for turn 1 (`system: 0`)
    while the provider reported 392 (the whole rendered prompt), and jaato
    scales later estimates by that ratio: 200 x 392/18 = 4356. The real prompt
    would be about 600 tokens.
  - **Tool calls work end to end** (the `tool` scenario: the agent-step screen,
    a synchronous client tool `tap`): the model calls `tap` by its wire id,
    jaato reads the call, runs the tool and returns the result, six model
    calls in one turn, 124 s. Its behaviour is poor: greedy decoding loops
    ("now on / already on" up to the 256-token cap, twice: 58 s), the first
    reply announces success before the result, and it taps again. Every call
    re-reads the whole prompt (4.7 s at 642 tokens up to 15.7 s at 2315: 52 s).
  - **After two changes** (Qwen's sampling settings in the profile, and a test
    harness whose tool keeps state and returns the whole new screen, with one
    Bluetooth switch): the task takes 2 calls (`tap(3)` once, then "The
    Bluetooth switch is now on… The task is done.") in 14.8 s. **Greedy on the
    corrected harness does the same** (2 calls, 13.3 s), so the loops came from
    the old harness (its tool answered "on" whatever was tapped, and two
    elements toggled Bluetooth), not demonstrably from greedy decoding. The
    sampling settings stay because they are the model's published defaults.
- **Sampling** (`../bench/sampling.h`): repetition penalty, temperature, top-k,
  top-p and a seeded draw, as Hugging Face's processors; `../bench/tools/check_sampling.py`
  finds the same candidate tokens and probabilities (largest difference 3.5e-7)
  in 100 trials over five settings. Greedy (temperature 0) gives the same tokens
  as before; one seed gives the same tokens twice, two seeds differ.

