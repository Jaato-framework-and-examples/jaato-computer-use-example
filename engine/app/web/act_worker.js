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
async function tapAndCheck(label, before) {
  const sw = findSwitch(before);
  if (!sw) throw new Error('no Bluetooth switch in the snapshot');
  const was = sw.flags.includes('checked');
  log(`${label}: tapping ${describe(sw)} (checked: ${was})`);
  const t = performance.now();
  const settle = nextSettle(8000);
  let res;
  try {
    res = await deviceRequest('act', {target: {ref: sw.ref, snapshotVersion: before.snapshotVersion}, action: 'CLICK'});
  } catch (e) {
    // controller/a11y/controller.py's policy: the screen churned between observe and act, so
    // retry ONCE with a version-independent selector for the same node (its view id here).
    if (e.code !== 'STALE' || !sw.viewId) throw e;
    log(`${label}: ${e.message} - retrying once with {viewId: ${sw.viewId}}`);
    res = await deviceRequest('act', {target: {viewId: sw.viewId}, action: 'CLICK'});
  }
  log(`${label}: act ${JSON.stringify(res)} in ${(performance.now() - t).toFixed(0)} ms`);
  const s = await settle;
  log(`${label}: settled ${JSON.stringify(s)} after ${(performance.now() - t).toFixed(0)} ms`);
  const after = await deviceRequest('observe', {includeScreenshot: false});
  const sw2 = findSwitch(after);
  const now = sw2 ? sw2.flags.includes('checked') : null;
  log(`${label}: switch checked ${was} -> ${now} ${now === !was ? '(CHANGED as expected)' : '(NOT changed)'}`);
  return after;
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
  log(`consent given after ${((performance.now() - t0) / 1000).toFixed(1)} s: ${snap.pkg} ${snap.activity}, ${snap.nodes.length} nodes`);
  snap = await tapAndCheck('tap 1', snap);
  await sleep(2000);
  snap = await tapAndCheck('tap 2 (restore)', snap);
  log(`configure (scope emptied, consent retracted): ${JSON.stringify(await deviceRequest('configure', {packageScope: []}))}`);
  log('worker: done');
})().catch((e) => log('[fatal] ' + e.message));
