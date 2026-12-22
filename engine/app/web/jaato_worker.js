// Boots jaato in Pyodide (the WASM spike's bundle: jaato source under /src,
// pure wheels and pyc overlay in site-packages, shims under /shims), installs
// the provider plugin's wheel, then runs jaato_session.py. Based on the
// spike's web/worker.js.
importScripts('engine_client.js', 'device_client.js', 'pyodide/pyodide.js');
const log = (m) => postMessage({log: m});
// Operator tasks typed on the page, in order; nextTask() resolves with the next one.
const tasks = [], taskWaiters = [];
addEventListener('message', (e) => {
  if (e.data.task === undefined) return;
  const w = taskWaiters.shift();
  w ? w(e.data.task) : tasks.push(e.data.task);
});
// The page's task box is usable only while the agent waits here for a task.
function nextTask() {
  if (tasks.length) return Promise.resolve(tasks.shift());
  postMessage({awaitingTask: true});
  return new Promise((r) => taskWaiters.push(r));
}
(async () => {
  const t0 = performance.now();
  const ms = () => Math.round(performance.now() - t0);
  const get = (url) => fetch(url).then((r) => { if (!r.ok) throw new Error(url + ': ' + r.status); return r.arrayBuffer(); });
  const archives = [['bundle.zip', '/', 'zip'], ['shims.zip', '/shims', 'zip']]
    .map(([url, dir, fmt]) => get(url).then((buf) => [buf, dir, fmt]));
  const files = fetch('jaato_files.json').then((r) => r.json());  // {plugin: wheel file, config: [.jaato paths], agent: zip}
  const tokenizer = get('models/tokenizer.json');
  const py = await loadPyodide({indexURL: 'pyodide/', stdout: log, stderr: log});
  log(`[boot] ${ms()} ms`);
  const packages = py.loadPackage(['pydantic', 'pyyaml', 'requests', 'httpx', 'jiter', 'jsonschema', 'cryptography',
    'rich', 'pygments', 'protobuf', 'typing-extensions', 'anyio', 'certifi', 'wcwidth', 'sniffio', 'distro', 'ssl',
    'openai', 'tiktoken'], {messageCallback: () => {}});
  for (const [buf, dir, fmt] of await Promise.all(archives)) py.unpackArchive(buf, fmt, {extractDir: dir});
  const wheel = (await files).plugin;
  // into site-packages (the spike bundle's SITE), with its dist-info and entry points
  py.unpackArchive(await get(wheel), 'wheel', {filename: wheel, extractDir: '/lib/python3.13/site-packages'});
  py.FS.mkdirTree('/models');
  py.FS.writeFile('/models/tokenizer.json', new Uint8Array(await tokenizer));
  await packages;
  log(`[ready] ${ms()} ms`);
  // the workspace's jaato config: the profile set mali-g720 (profile chat)
  for (const f of (await files).config) {  // the workspace's jaato profiles and personas
    py.FS.mkdirTree('/ws/' + f.slice(0, f.lastIndexOf('/')));
    py.FS.writeFile('/ws/' + f, new Uint8Array(await get('jaato_ws/' + f)));
  }
  // the device operator: the repository controller's package, copied in (agent/), at /agent
  py.unpackArchive(await get((await files).agent), 'zip', {extractDir: '/agent'});
  const script = new URLSearchParams(location.search).get('script') || 'jaato_session.py';
  log(`[script] ${script}`);
  try { await py.runPythonAsync(await (await fetch(script)).text()); }
  catch (e) { log('[fatal] ' + e.message); }
  log(`[done] ${ms()} ms`);
})();
