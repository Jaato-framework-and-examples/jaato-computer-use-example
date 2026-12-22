importScripts('device_client.js');
const log = (s) => postMessage({log: s});
const SETTINGS = 'com.android.settings';
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let settledWaiters = [];
deviceOnEvent((ev, data) => {
  if (ev === 'settled') { const ws = settledWaiters; settledWaiters = []; ws.forEach((f) => f(data)); }
  if (ev !== 'settled') log(`event ${ev}: ${JSON.stringify(data).slice(0, 160)}`);
});
const nextSettle = (ms) => Promise.race([new Promise((r) => settledWaiters.push(r)),
                                         sleep(ms).then(() => ({reason: 'no settled event within ' + ms + ' ms'}))]);
const describe = (n) => `ref ${n.ref} ${n.cls.split('.').pop()} text=${JSON.stringify(n.text)} desc=${JSON.stringify(n.desc)} ` +
                        `viewId=${n.viewId} flags=[${n.flags.join(',')}]`;
// The Bluetooth on/off switch: a checkable node whose own text, description, view id, or
// parent's text names Bluetooth.
function findSwitch(snap) {
  const byRef = new Map(snap.nodes.map((n) => [n.ref, n]));
  const names = (n) => [n.text, n.desc, n.viewId].filter(Boolean).join(' ');
  const cands = snap.nodes.filter((n) => n.flags.includes('checkable'));
  cands.forEach((n) => log('  checkable: ' + describe(n) + (byRef.get(n.parent) ? ` parent text=${JSON.stringify(byRef.get(n.parent).text)}` : '')));
  return cands.find((n) => /bluetooth/i.test(names(n)) || /bluetooth/i.test(names(byRef.get(n.parent) || {}))) || null;
}
// Tap a node with controller/a11y's recovery chain: the ref (tightest binding); on STALE (the
// screen churned) once more by a version-independent selector (controller.py); on
// NOT_ACTIONABLE for a click (the node does not take ACTION_CLICK itself, e.g. Samsung's
// switch-bar switch) a gesture tap at the centre of its bounds (grounding.describe_recovery).
async function clickNode(label, n, version) {
  const tap = () => {
    const [l, t, r, b] = n.bounds, x = Math.round((l + r) / 2), y = Math.round((t + b) / 2);
    log(`${label}: CLICK not actionable - gesture tap at (${x}, ${y})`);
    return deviceRequest('act', {target: {bounds: n.bounds}, action: 'GESTURE',
                                 gesture: {type: 'tap', path: [[x, y]], durationMs: 60}});
  };
  try {
    return await deviceRequest('act', {target: {ref: n.ref, snapshotVersion: version}, action: 'CLICK'});
  } catch (e) {
    if (e.code === 'NOT_ACTIONABLE') return tap();
    if (e.code !== 'STALE' || !n.viewId) throw e;
    log(`${label}: ${e.message} - retrying once with {viewId: ${n.viewId}}`);
    try {
      return await deviceRequest('act', {target: {viewId: n.viewId}, action: 'CLICK'});
    } catch (e2) {
      if (e2.code === 'NOT_ACTIONABLE') return tap();
      throw e2;
    }
  }
}

async function tapAndCheck(label, before) {
  const sw = findSwitch(before);
  if (!sw) throw new Error('no Bluetooth switch in the snapshot');
  const was = sw.flags.includes('checked');
  log(`${label}: tapping ${describe(sw)} (checked: ${was})`);
  const t = performance.now();
  const settle = nextSettle(8000);
  const res = await clickNode(label, sw, before.snapshotVersion);
  log(`${label}: act ${JSON.stringify(res)} in ${(performance.now() - t).toFixed(0)} ms`);
  const s = await settle;
  log(`${label}: settled ${JSON.stringify(s)} after ${(performance.now() - t).toFixed(0)} ms`);
  const after = await deviceRequest('observe', {includeScreenshot: false});
  const sw2 = findSwitch(after);
  const now = sw2 ? sw2.flags.includes('checked') : null;
  log(`${label}: switch checked ${was} -> ${now} ${now === !was ? '(CHANGED as expected)' : '(NOT changed)'}`);
  return after;
}
// Samsung confirms turning Bluetooth off with a dialog (BluetoothOffDialog: "Cancelar" /
// "Desactivar"). Answer it with Cancelar, by text: Bluetooth stays on.
async function cancelDialog(label, snap) {
  const btn = snap.nodes.find((n) => n.text === 'Cancelar' && n.flags.includes('clickable'));
  if (!btn) return null;
  log(`${label}: dialog on screen (${snap.activity}): ` +
      snap.nodes.filter((n) => n.text).map((n) => JSON.stringify(n.text)).slice(0, 6).join(', '));
  const settle = nextSettle(8000);
  log(`${label}: tapping "Cancelar": ${JSON.stringify(await deviceRequest('act', {target: {text: 'Cancelar'}, action: 'CLICK'}))}`);
  log(`${label}: settled ${JSON.stringify(await settle)}`);
  return deviceRequest('observe', {includeScreenshot: false});
}

(async () => {
  const hello = await deviceConnect();
  log(`hello: sdk ${hello.androidSdk}, screen ${JSON.stringify(hello.screen)}`);
  const settle = {quietWindowMs: 500, hardTimeoutMs: 5000, eventMask: ['WINDOW_CONTENT_CHANGED', 'WINDOW_STATE_CHANGED'],
                  packageScope: [SETTINGS], mode: 'quiet'};
  log(`configure: ${JSON.stringify(await deviceRequest('configure', {packageScope: [SETTINGS], settle}))} ` +
      '- approve Settings on the tablet (notification or overlay)');
  let snap, t0 = performance.now();
  for (;;) {  // until the operator approves (or 5 minutes)
    snap = await deviceRequest('observe', {includeScreenshot: false});
    if (snap.nodes.length) break;
    if (performance.now() - t0 > 300000) throw new Error('no consent within 5 minutes');
    await sleep(2000);
  }
  log(`in scope after ${((performance.now() - t0) / 1000).toFixed(1)} s: ${snap.pkg} ${snap.activity}, ${snap.nodes.length} nodes`);
  snap = (await cancelDialog('start', snap)) || snap;  // a dialog left from an earlier run
  snap = await tapAndCheck('tap', snap);
  const after = await cancelDialog('confirmation', snap);
  if (after) {
    const sw = findSwitch(after);
    log(`after Cancelar: switch checked ${sw ? sw.flags.includes('checked') : null} (Bluetooth stays on)`);
  }
  log(`configure (scope emptied, consent retracted): ${JSON.stringify(await deviceRequest('configure', {packageScope: []}))}`);
  log('worker: done');
})().catch((e) => log('[fatal] ' + e.message));
