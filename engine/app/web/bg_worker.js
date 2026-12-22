// The worker half of the background probe: a tick every second, and engine
// generations back to back (48 greedy tokens after a short prompt), each with
// the worker's own timestamps.
importScripts('engine_client.js');
const t0 = Date.now();
const at = () => ((Date.now() - t0) / 1000).toFixed(1);
setInterval(() => postMessage({log: `worker tick +${at()} s`}), 1000);
(async () => {
  await engineOpen();
  const ids = [151644, 872, 198, 40451, 264, 2805, 3364, 13, 151645, 198, 151644, 77091, 198];  // user: "Tell a short story."
  for (let i = 1; ; i++) {
    const s = at();
    const r = await engineGenerate(ids, 48, [151645, 151643], [0, 1, 1, 1, 0]);
    postMessage({log: `worker generation ${i}: +${s} -> +${at()} s, ${r.tokens.length} tokens, steps ${r.genMs.toFixed(0)} ms`});
  }
})();
