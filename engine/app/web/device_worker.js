importScripts('device_client.js');
const log = (s) => postMessage({log: s});
(async () => {
  deviceOnEvent((ev, data) => log(`event ${ev}: ${JSON.stringify(data).slice(0, 200)}`));
  log('worker: connecting (waits until the accessibility service is enabled and CONNECT is on)');
  let t = performance.now();
  const hello = await deviceConnect();
  log(`hello in ${(performance.now() - t).toFixed(0)} ms: platform ${hello.platform}, sdk ${hello.androidSdk}, ` +
      `capabilities ${JSON.stringify(hello.capabilities)}, screen ${JSON.stringify(hello.screen)}`);
  t = performance.now();
  const pong = await deviceRequest('ping');
  log(`ping round trip ${(performance.now() - t).toFixed(1)} ms: ${JSON.stringify(pong)}`);
  const win = await deviceRequest('windows');
  log(`windows (metadata only): ${JSON.stringify(win).slice(0, 300)}`);
  const snap = await deviceRequest('observe', {includeScreenshot: false});
  log(`observe with no package in scope: ${JSON.stringify(snap).slice(0, 300)}`);
  log('worker: done');
})().catch((e) => log('[fatal] ' + e.message));
