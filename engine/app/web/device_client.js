// Worker half of the device channel (engine_bridge.js attachDevice): android-bridge's wire
// protocol (docs/01-PROTOCOL.md) as promises. deviceConnect() resolves with the service's
// `hello`; deviceRequest(verb, args) with the response's data (rejects on ok:false, or when
// the service is not connected); deviceOnEvent(fn) sees every unsolicited event.
// For the agent's in-app session (agent/a11y/local_session.py), which cannot run a background
// pump while a tool handler blocks: `settled` events queue here until deviceWaitSettled() takes
// them (the original session's asyncio.Queue), and `bye` is recorded (deviceState()).
// deviceAskApproval(summary, reason) asks the operator to approve one action (ActionApprovals).
let deviceSeq = 0, deviceHello = null, deviceAlive = false, deviceByeReason = null, approvalSeq = 0;
const devicePending = new Map(), deviceEventFns = [], settledQueue = [], settledWaiters = [], approvalPending = new Map();
addEventListener('message', (e) => {
  const m = e.data;
  if (m.bridge === 'frame') {
    const f = JSON.parse(m.text);
    if (f.kind === 'res') {
      const p = devicePending.get(f.id);
      if (!p) return;
      devicePending.delete(f.id);
      f.ok ? p.resolve(f.data) : p.reject(Object.assign(new Error(`${f.error.code}: ${f.error.message}`), {code: f.error.code}));
    } else if (f.kind === 'event') {
      if (f.event === 'hello') { deviceAlive = true; deviceByeReason = null; }
      if (f.event === 'bye') { deviceAlive = false; deviceByeReason = f.data.reason; }
      if (f.event === 'settled') {
        const w = settledWaiters.shift();
        w ? w(f.data) : settledQueue.push(f.data);
      }
      if (f.event === 'hello' && deviceHello) { const h = deviceHello; deviceHello = null; h(f.data); }
      for (const fn of deviceEventFns) fn(f.event, f.data);
    }
  } else if (m.bridge === 'approval') {
    const p = approvalPending.get(m.id);
    if (p) { approvalPending.delete(m.id); p(m.allow); }
  } else if (m.bridge === 'unsent') {
    const id = JSON.parse(m.frame).id, p = devicePending.get(id);
    if (p) { devicePending.delete(id); p.reject(new Error('not connected: is the accessibility service on and control allowed?')); }
  }
});
function deviceConnect() {
  return new Promise((resolve) => { deviceHello = resolve; postMessage({bridge: 'connect'}); });
}
function deviceRequest(verb, args) {
  const id = 'r-' + (++deviceSeq);
  return new Promise((resolve, reject) => {
    devicePending.set(id, {resolve, reject});
    postMessage({bridge: 'send', frame: JSON.stringify({kind: 'req', id, verb, pv: 1, args: args || {}})});
  });
}
function deviceOnEvent(fn) { deviceEventFns.push(fn); }
// The next `settled` event (already queued, or the next to arrive); rejects TIMEOUT after timeoutMs.
function deviceWaitSettled(timeoutMs) {
  if (settledQueue.length) return Promise.resolve(settledQueue.shift());
  return new Promise((resolve, reject) => {
    const w = (d) => { clearTimeout(t); resolve(d); };
    const t = setTimeout(() => {
      const i = settledWaiters.indexOf(w);
      if (i >= 0) settledWaiters.splice(i, 1);
      reject(Object.assign(new Error('TIMEOUT: settled event not received'), {code: 'TIMEOUT'}));
    }, timeoutMs);
    settledWaiters.push(w);
  });
}
function deviceState() { return {alive: deviceAlive, byeReason: deviceByeReason}; }
// Ask the operator to approve one action; resolves true (Allow) or false (Deny). The caller
// withdraws an unanswered question with deviceCancelApproval(id) (its id is the promise's .id).
function deviceAskApproval(summary, reason) {
  const id = ++approvalSeq;
  const p = new Promise((resolve) => {
    approvalPending.set(id, resolve);
    postMessage({bridge: 'askApproval', id, summary, reason});
  });
  p.id = id;
  return p;
}
function deviceCancelApproval(id) {
  approvalPending.delete(id);
  postMessage({bridge: 'cancelApproval', id});
}

