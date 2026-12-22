// Boots jaato in Pyodide (the WASM spike's bundle: jaato source under /src,
// pure wheels and pyc overlay in site-packages, shims under /shims), installs
// the provider plugin's wheel, then runs jaato_session.py. Based on the
// spike's web/worker.js.
importScripts('engine_client.js', 'pyodide/pyodide.js');
const log = (m) => postMessage({log: m});
(async () => {
  const t0 = performance.now();
  const ms = () => Math.round(performance.now() - t0);
  const get = (url) => fetch(url).then((r) => { if (!r.ok) throw new Error(url + ': ' + r.status); return r.arrayBuffer(); });
  const archives = [['bundle.zip', '/', 'zip'], ['shims.zip', '/shims', 'zip']]
    .map(([url, dir, fmt]) => get(url).then((buf) => [buf, dir, fmt]));
  const files = fetch('jaato_files.json').then((r) => r.json());  // {plugin: wheel file name}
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
  const prof = '.jaato/profiles/mali-g720/chat.yaml';
  py.FS.mkdirTree('/ws/.jaato/profiles/mali-g720');
  py.FS.writeFile('/ws/' + prof, new Uint8Array(await get('jaato_ws/' + prof)));
  try { await py.runPythonAsync(await (await fetch('jaato_session.py')).text()); }
  catch (e) { log('[fatal] ' + e.message); }
  log(`[done] ${ms()} ms`);
})();
