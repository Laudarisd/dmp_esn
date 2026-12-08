importScripts('experiment_page/engine.js?v=2');

onmessage = event => {
  try {
    const { c, sweep } = event.data;
    if (sweep) {
      const rows = [];
      for (const value of sweep.values) {
        const cfg = { ...c, [sweep.key]: value };
        const d = dataset(cfg);
        const tr = [];
        for (let i = 0; i < c.seeds; i += 1) {
          tr.push(trial(cfg, d, c.seed + i).metrics);
          postMessage({ progress: `${sweep.key} = ${value}; seed ${i + 1}/${c.seeds}` });
        }
        rows.push({ v: value, tr });
      }
      postMessage({ sweep: rows });
      return;
    }

    const d = dataset(c);
    const tr = [];
    let first;
    for (let i = 0; i < c.seeds; i += 1) {
      const result = trial(c, d, c.seed + i, i === 0);
      if (i === 0) first = result;
      tr.push(result.metrics);
      postMessage({ progress: `Completed seed ${i + 1}/${c.seeds}` });
    }
    postMessage({ c, d, first, tr });
  } catch (error) {
    postMessage({ error: error.message });
  }
};
