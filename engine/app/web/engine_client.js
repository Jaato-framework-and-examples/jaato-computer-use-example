// Worker half of the bridge (engine_bridge.js): the GPU engine as promises.
// From Python: pyodide.ffi.run_sync(js.engineGenerate(...)) blocks a
// synchronous call until the promise settles (JSPI; the call must run under
// runPythonAsync).
let engineReq = 0, engineOpening = null;
const enginePending = new Map();  // req -> {tokens, onToken, resolve, reject}
addEventListener('message', (e) => {
  const m = e.data;
  // Replies to requests this page never made (a previous page's, delivered after a reload) are ignored.
  if (m.engine === 'opened') {
    const p = engineOpening; engineOpening = null;
    if (!p) return;
    m.ok ? p.resolve({ms: m.ms, ctx: m.ctx}) : p.reject(new Error('engine failed to open'));
  } else if (m.engine === 'token') {
    const p = enginePending.get(m.req);
    if (!p) return;
    p.tokens.push(m.token);
    if (p.onToken) p.onToken(m.token);
  } else if (m.engine === 'done') {
    const p = enginePending.get(m.req); enginePending.delete(m.req);
    if (!p) return;
    if (m.st[0] === -1) p.reject(new Error("prompt + new tokens over the engine's context"));
    else if (m.st[0] === -2) p.reject(new Error('sampling settings out of range'));
    else p.resolve({tokens: p.tokens, promptMs: m.st[1], genMs: m.st[2], stepGpuMs: m.st[3], promptReused: m.st[4], genPasses: m.st[5]});
  }
});
// Loads the weights (the app does it once; later calls answer at once);
// resolves to {ms, ctx}: the time it took and the engine's context size (tokens).
function engineOpen() {
  return new Promise((resolve, reject) => { engineOpening = {resolve, reject}; postMessage({engine: 'open'}); });
}
// Generation after ids; sampling = [temperature, top_k, top_p, repetition_penalty,
// seed] (temperature 0 = greedy; engine.h). onToken(token), if given, sees each new
// token as it arrives. Resolves to {tokens, promptMs, genMs, stepGpuMs, promptReused}.
function engineGenerate(ids, maxNew, stop, sampling, onToken) {
  const req = ++engineReq;
  return new Promise((resolve, reject) => {
    enginePending.set(req, {tokens: [], onToken, resolve, reject});
    postMessage({engine: 'generate', req, ids: Array.from(ids), maxNew, stop: Array.from(stop),
                 sampling: Array.from(sampling)});
  });
}
