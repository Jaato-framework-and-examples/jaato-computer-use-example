// Main-thread half of the worker <-> GPU engine bridge. A worker cannot reach
// the app's MaliEngine JavaScript interface (it exists on the page's window
// only), so the worker posts requests here; this side calls MaliEngine, and
// the app's callbacks (engineOpened / engineToken / engineDone, run on this
// thread) are posted back to the worker, where engine_client.js turns them into
// promises that Python blocks on with pyodide.ffi.run_sync (JSPI).
// (SharedArrayBuffer + Atomics.wait was the first design: Android WebView does
// not provide SharedArrayBuffer even with COOP/COEP headers.)
let engineWorker = null;

// Answers engine requests from `worker`: {engine: 'open'} or
// {engine: 'generate', req, ids, maxNew, stop, sampling}.
function attachEngine(worker) {
  engineWorker = worker;
  worker.addEventListener('message', (e) => {
    const m = e.data;
    if (m.engine === 'open') MaliEngine.open();
    else if (m.engine === 'generate') MaliEngine.generate(m.req, m.ids.join(','), m.maxNew, m.stop.join(','), m.sampling.join(','));
  });
}
function engineOpened(r, ms, ctx) { engineWorker.postMessage({engine: 'opened', ok: r === 0, ms, ctx}); }
function engineToken(req, token) { engineWorker.postMessage({engine: 'token', req, token}); }
function engineDone(req, st) { engineWorker.postMessage({engine: 'done', req, st}); }
