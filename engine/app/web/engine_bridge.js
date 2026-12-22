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

// The device half: the accessibility service copied from android-bridge, reached through the
// app's MaliBridge interface (its in-app LocalChannel). The worker sends {bridge: 'connect'},
// {bridge: 'send', frame}, {bridge: 'disconnect'} and action approvals ({bridge: 'askApproval',
// id, summary, reason} / {bridge: 'cancelApproval', id}); the service's frames come back here as
// bridgeFrame(text) / bridgeBinary(base64) and go on to the worker as {bridge: 'frame', text}
// and {bridge: 'binary', b64}. device_client.js is the worker's side.
function attachDevice(worker) {
  worker.addEventListener('message', (e) => {
    const m = e.data;
    if (m.bridge === 'connect') MaliBridge.connect();
    else if (m.bridge === 'send') {
      if (!MaliBridge.send(m.frame)) worker.postMessage({bridge: 'unsent', frame: m.frame});
    } else if (m.bridge === 'disconnect') MaliBridge.disconnect();
    else if (m.bridge === 'askApproval') MaliBridge.askApproval(m.id, m.summary, m.reason);
    else if (m.bridge === 'cancelApproval') MaliBridge.cancelApproval(m.id);
  });
  // the operator's answer to an action approval (overlay or notification, ActionApprovals)
  self.approvalAnswer = (id, allow) => worker.postMessage({bridge: 'approval', id, allow});
  self.bridgeFrame = (text) => worker.postMessage({bridge: 'frame', text});
  self.bridgeBinary = (b64) => worker.postMessage({bridge: 'binary', b64});
}

