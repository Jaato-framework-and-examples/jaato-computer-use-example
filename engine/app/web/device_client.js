// Worker half of the device channel (engine_bridge.js attachDevice): android-bridge's wire
// protocol (docs/01-PROTOCOL.md) as promises. deviceConnect() resolves with the service's
// `hello`; deviceRequest(verb, args) with the response's data (rejects on ok:false, or when
// the service is not connected); deviceOnEvent(fn) sees every unsolicited event.
let deviceSeq = 0, deviceHello = null;
const devicePending = new Map(), deviceEventFns = [];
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
      if (f.event === 'hello' && deviceHello) { const h = deviceHello; deviceHello = null; h(f.data); }
      for (const fn of deviceEventFns) fn(f.event, f.data);
    }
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
