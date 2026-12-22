importScripts('engine_client.js', 'pyodide/pyodide.js');
function log(s) { postMessage({log: s}); }
(async () => {
  const t0 = performance.now();
  const py = await loadPyodide({indexURL: 'pyodide/', stdout: log, stderr: log});
  log(`worker: Pyodide ${py.version} loaded in ${(performance.now() - t0).toFixed(0)} ms`);
  const x = new XMLHttpRequest();  // the prompt's token ids (gen_check.py encode, as JSON)
  x.open('GET', 'probe_ids.json', false);
  x.send();
  self.probeIds = JSON.parse(x.responseText);
  try {
    await py.runPythonAsync(`
import time
import js
from pyodide.ffi import run_sync, to_js

def generate(ids, max_new):
    """Synchronous, like a jaato provider's complete(): blocks on the engine via JSPI."""
    r = run_sync(js.engineGenerate(to_js(ids), max_new, to_js([151643, 151645]), to_js([0, 1, 1, 1, 0])))  # greedy
    return list(r.tokens), r.promptMs, r.genMs, r.stepGpuMs

async def main():
    t = time.time()
    run_sync(js.engineOpen()).ms
    print(f"python: engine opened in {time.time() - t:.1f} s (run_sync)")
    ids = list(js.probeIds)
    for run in (1, 2):
        t = time.time()
        toks, pms, gms, gpu = generate(ids, 64)  # a plain synchronous call inside the async chain
        print(f"python: run {run}: {len(ids)} prompt tokens -> {len(toks)} new: {' '.join(map(str, toks))}")
        print(f"python: run {run}: {time.time() - t:.2f} s; engine prompt {pms:.0f} ms, steps {gms:.0f} ms, GPU {gpu:.1f} ms/step")

await main()
`);
  } catch (e) { log('[fatal] ' + e.message); }
  log('worker: done');
})();
