(() => {
  const byId = id => document.getElementById(id);
  const signalCanvas = byId('liveSignalCanvas');
  const stateCanvas = byId('liveStateCanvas');
  const pruningNetworkCanvas = byId('pruningNetworkCanvas');
  const pruningScoreCanvas = byId('pruningScoreCanvas');
  const pruningTraceCanvas = byId('pruningTraceCanvas');
  const liveSlider = byId('liveTimeSlider');
  const legacySlider = byId('time');
  const playButton = byId('livePlay');
  const legacyPlay = byId('play');
  const channelSelect = byId('liveChannel');
  const pruneSlider = byId('pruningPreview');
  const pruneOutput = byId('pruningPreviewValue');
  const pruneInput = byId('prune');
  const pruneNote = byId('pruningPreviewNote');
  const animateButton = byId('animatePruning');
  const reducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  const TEAL = [4, 102, 95], RED = [200, 32, 60], GREY = [128, 144, 160];
  const channelNames = ['X', 'Y', 'Z'];
  const channelColors = ['#0f2f57', '#9a5200', '#5a3a94'];

  let lastTime = -1;
  let lastResult = null;
  let dirty = true;            // redraw everything on the next frame
  let ratio = null;            // pruning percentage currently shown by the slider
  let keep = new Set();        // neurons retained at `ratio` (exact: ranking does not depend on the ratio)
  let fade = null;             // per-neuron 1 = retained … 0 = pruned, eased every frame
  let layout = null;           // cached node positions / edges / index maps for the current result
  let pending = null;          // ratio waiting to be recomputed
  let liveStarted = 0;         // start time of the in-flight live recompute
  let lastBusy = false;
  let animation = null;        // { from, to, start, duration }
  let traceKey = '';
  let trace = new Map();       // ratio → mean NRMSE per method, for the current settings
  let sweepWorker = null;      // background worker that fills the trace at 10% steps
  let animationEnded = 0;
  let exportScale = 0;         // set while re-drawing a canvas at print resolution

  const selectedChannel = () => Math.min(Number(channelSelect.value) || 0, active ? active.d.p - 1 : 0);
  const mix = (a, b, t, alpha = 1) => `rgba(${a.map((v, i) => Math.round(v + (b[i] - v) * t)).join(',')},${alpha})`;
  const appliedRatio = () => Math.round(active.c.prune * 100);

  function prepare(canvas) {
    const rect = canvas.getBoundingClientRect();
    const scale = exportScale || window.devicePixelRatio || 1;
    const width = Math.max(320, rect.width);
    const height = Math.max(190, rect.height);
    const pixelWidth = Math.round(width * scale), pixelHeight = Math.round(height * scale);
    if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) { canvas.width = pixelWidth; canvas.height = pixelHeight; }
    const context = canvas.getContext('2d');
    context.setTransform(scale, 0, 0, scale, 0, 0);
    context.clearRect(0, 0, width, height);
    context.globalAlpha = 1;
    return { context, width, height };
  }

  function axes(context, width, height, yMin, yMax, xMax) {
    const left = 54, right = width - 14, top = 12, bottom = height - 38;
    context.font = '12px system-ui';
    context.strokeStyle = '#cdd7e0';
    context.fillStyle = '#14212f';
    context.lineWidth = 1;
    for (let i = 0; i <= 4; i += 1) {
      const y = top + (bottom - top) * i / 4;
      const value = yMax - (yMax - yMin) * i / 4;
      context.beginPath(); context.moveTo(left, y); context.lineTo(right, y); context.stroke();
      context.textAlign = 'right'; context.fillText(value.toFixed(2), left - 7, y + 4);
    }
    context.textAlign = 'center';
    for (const t of niceTicks(0, xMax, 5)) context.fillText(String(t), left + t / Math.max(1, xMax) * (right - left), bottom + 16);
    context.fillStyle = '#0b1826';
    context.textAlign = 'center'; context.fillText('Time step t', (left + right) / 2, height - 6);
    context.save(); context.translate(13, (top + bottom) / 2); context.rotate(-Math.PI / 2); context.fillText('Normalized value', 0, 0); context.restore();
    return { left, right, top, bottom, x: t => left + t / Math.max(1, xMax) * (right - left), y: v => bottom - (v - yMin) / Math.max(1e-9, yMax - yMin) * (bottom - top) };
  }

  function line(context, points, map, color, width = 1.7) {
    context.strokeStyle = color; context.lineWidth = width; context.beginPath();
    let started = false;
    for (const [t, value] of points) {
      if (!Number.isFinite(value)) { started = false; continue; }
      const x = map.x(t), y = map.y(value);
      if (!started) { context.moveTo(x, y); started = true; } else context.lineTo(x, y);
    }
    context.stroke();
  }

  // ---- pruning preview state -------------------------------------------------

  function keepSetFor(percent) {
    const g = active.first.g, count = active.first.models.Full.N, fraction = percent / 100;
    const retained = Math.max(4, Math.round(count * (1 - fraction))); // same rule as the engine
    return new Set(g.ranked.slice(0, retained).map(entry => entry.idx));
  }

  function buildLayout() {
    const model = active.first.models.Full, count = model.N;
    const points = Array.from({ length: count }, (_, index) => {
      const r = Math.sqrt((index + .5) / count), angle = index * 2.399963;
      return [r * Math.cos(angle), r * Math.sin(angle)];
    });
    const edges = [];
    for (let target = 0; target < count; target += 1) for (let source = 0; source < count; source += 1) {
      const value = model.W[target * count + source];
      if (value && source !== target) edges.push([source, target, Math.abs(value)]);
    }
    edges.sort((a, b) => b[2] - a[2]);
    const position = new Map(active.first.g.keptIndices.map((index, slot) => [index, slot]));
    layout = { count, points, edges: edges.slice(0, Math.min(edges.length, count * 3)), position };
  }

  function showRatio(percent) {
    ratio = percent;
    pruneSlider.value = String(percent);
    pruneOutput.textContent = `${percent}%`;
    if (active) keep = keepSetFor(percent);
    dirty = true;
  }

  // The user asked for a new ratio: preview it instantly and queue a real recompute.
  function requestRatio(percent) {
    percent = Math.max(0, Math.min(80, Math.round(percent)));
    showRatio(percent);
    pruneInput.value = String(percent);
    if (!active) return;
    pending = (percent === appliedRatio() && !worker) ? null : percent;
  }

  // Start the queued recompute; let a quick in-flight run finish so plots update progressively.
  function pump() {
    if (!worker) liveStarted = 0;
    if (pending === null) return;
    if (worker && liveStarted && performance.now() - liveStarted < 600) return;
    pending = null;
    try {
      launch(config(), undefined, true);
      liveStarted = performance.now();
    } catch (error) {
      byId('status').classList.add('warning');
      byId('status').textContent = 'Check: ' + error.message;
    }
  }

  function onResult() {
    const count = active.first.models.Full.N;
    buildLayout();
    const names = active.d.p > 1 ? channelNames.slice(0, active.d.p) : ['u₁'];
    const previous = channelSelect.value;
    channelSelect.innerHTML = names.map((name, index) => `<option value="${index}">${name}</option>`).join('');
    if (Number(previous) < names.length) channelSelect.value = previous;

    // Follow the computed ratio unless the user is already ahead of it.
    if (ratio === null || (pending === null && !animation)) showRatio(appliedRatio());
    else keep = keepSetFor(ratio);
    if (!fade || fade.length !== count) fade = Float32Array.from({ length: count }, (_, index) => keep.has(index) ? 1 : 0);

    // Remember what this ratio did to the forecast error (mean over the paired seeds).
    const { prune, ...rest } = active.c;
    const key = JSON.stringify(rest);
    const fresh = key !== traceKey;
    if (fresh) { traceKey = key; trace = new Map(); }
    trace.set(appliedRatio(), summarize(active.tr));
    if (fresh) fillTrace(active.c, key);
  }

  // Mean NRMSE per method over the paired seeds.
  function summarize(runs) {
    const names = runs[0].map(metric => metric.name);
    const average = name => { const i = names.indexOf(name); return runs.reduce((sum, run) => sum + run[i].nrmse, 0) / runs.length; };
    return { Full: average('Full'), DMP: average('DMP'), Random: average('Random') };
  }

  // Fill the error-vs-ratio curve in the background, one ratio at a time, so it is never a single dot.
  function fillTrace(c, key) {
    if (sweepWorker) sweepWorker.terminate();
    const queue = [0, 10, 20, 30, 40, 50, 60, 70, 80].filter(percent => !trace.has(percent));
    const background = sweepWorker = new Worker('worker.js');
    const next = () => {
      if (!queue.length || key !== traceKey) { background.terminate(); if (sweepWorker === background) sweepWorker = null; dirty = true; return; }
      background.postMessage({ c, sweep: { key: 'prune', values: [queue[0] / 100] } });
    };
    background.onmessage = event => {
      if (event.data.progress) return;
      const percent = queue.shift();
      if (event.data.sweep && key === traceKey && !trace.has(percent)) { trace.set(percent, summarize(event.data.sweep[0].tr)); dirty = true; }
      if (event.data.error) queue.length = 0;
      next();
    };
    background.onerror = () => { queue.length = 0; next(); };
    next();
  }

  function stepAnimation(now) {
    if (!animation) return;
    const progress = Math.min(1, (now - animation.start) / animation.duration);
    const value = Math.round(animation.from + (animation.to - animation.from) * progress);
    if (value !== ratio) requestRatio(value);
    if (progress >= 1) stopAnimation();
  }

  function stopAnimation() {
    if (animation) animationEnded = performance.now();
    animation = null;
    animateButton.textContent = 'Animate';
  }

  function stepFade() {
    if (!fade) return false;
    let moving = false;
    for (let index = 0; index < fade.length; index += 1) {
      const target = keep.has(index) ? 1 : 0, gap = target - fade[index];
      if (gap === 0) continue;
      if (reducedMotion || Math.abs(gap) < .012) fade[index] = target;
      else fade[index] += gap * .16;
      moving = true;
    }
    return moving;
  }

  // ---- drawing ---------------------------------------------------------------

  function drawSignal(time) {
    const { context, width, height } = prepare(signalCanvas);
    const rows = active.d.rows;
    const channel = selectedChannel();
    const forecast = active.first.runs.DMP.pred[channel];
    const truth = active.first.runs.Full.truth[channel];
    const start = active.d.b;
    const predicted = forecast.map((value, index) => [start + index, value]);
    const observedSeries = Array.from({ length: active.d.p }, (_, k) => rows.map((row, index) => [index, row[k]]));
    let min = Infinity, max = -Infinity;
    for (const series of observedSeries) for (const point of series) { if (point[1] < min) min = point[1]; if (point[1] > max) max = point[1]; }
    for (const value of truth) { if (value < min) min = value; if (value > max) max = value; }
    // Follow the forecast, but only up to 25% beyond the data so a diverging forecast cannot flatten everything else.
    const span = max - min, pad = Math.max(.08, span * .08);
    let low = min, high = max;
    for (const value of forecast) { if (value < low) low = value; if (value > high) high = value; }
    const map = axes(context, width, height, Math.max(low, min - span * .25) - pad, Math.min(high, max + span * .25) + pad, rows.length - 1);
    context.save(); context.beginPath(); context.rect(map.left, map.top, map.right - map.left, map.bottom - map.top); context.clip();
    observedSeries.forEach((series, k) => line(context, series, map, channelColors[k], k === channel ? 1.9 : 1.15));
    line(context, predicted, map, '#04665f', 2.1);
    context.restore();
    context.strokeStyle = '#c8203c'; context.lineWidth = 2; context.beginPath(); context.moveTo(map.x(time), map.top); context.lineTo(map.x(time), map.bottom); context.stroke();
    let legendX = map.left + 6;
    context.font = '12px system-ui';
    observedSeries.forEach((_, k) => { context.fillStyle = channelColors[k]; context.fillRect(legendX, map.top + 5, 12, 3); context.fillStyle = '#14212f'; context.textAlign = 'left'; const name = active.d.p > 1 ? channelNames[k] : 'u₁'; context.fillText(name, legendX + 17, map.top + 10); legendX += 43; });
    context.fillStyle = '#04665f'; context.fillRect(legendX, map.top + 5, 12, 3); context.fillStyle = '#14212f'; context.textAlign = 'left';
    context.fillText(`DMP forecast (${appliedRatio()}% pruned)`, legendX + 17, map.top + 10);
  }

  function drawStates(time) {
    const { context, width, height } = prepare(stateCanvas);
    const full = active.first.runs.Full, reduced = active.first.runs.DMP;
    const count = layout.count, reducedCount = active.first.models.DMP.N;
    const safeTime = Math.min(full.T - 1, Math.max(0, time));
    const left = 47, right = width - 12, top = 16, bottom = height - 38, zero = (top + bottom) / 2, half = (bottom - top) / 2;
    context.strokeStyle = '#cdd7e0'; context.lineWidth = 1; context.beginPath(); context.moveTo(left, zero); context.lineTo(right, zero); context.stroke();
    const bar = (right - left) / count, barWidth = Math.max(1, bar - 1);
    for (let index = 0; index < count; index += 1) {
      const original = full.X[safeTime * count + index];
      const slot = layout.position.get(index);
      // Retained neurons show their activation inside the pruned reservoir once it has been computed.
      const value = slot === undefined ? original : reduced.X[safeTime * reducedCount + slot];
      const level = fade[index], x = left + index * bar + .5;
      const magnitude = Math.min(1, Math.abs(value)) * half * (.25 + .75 * level);
      context.fillStyle = mix(GREY, TEAL, level, .45 + .55 * level);
      context.fillRect(x, value >= 0 ? zero - magnitude : zero, barWidth, magnitude);
      if (level > .5) {
        const y = zero - Math.max(-1, Math.min(1, original)) * half;
        context.fillStyle = `rgba(16,37,63,${level})`;
        context.fillRect(x - .5, y - 1, barWidth + 1, 2);
      }
    }
    context.font = '12px system-ui'; context.fillStyle = '#14212f'; context.textAlign = 'right'; context.fillText('+1', left - 6, top + 4); context.fillText('0', left - 6, zero + 4); context.fillText('−1', left - 6, bottom + 4);
    context.fillStyle = '#0b1826'; context.textAlign = 'center'; context.fillText('Neuron index i', (left + right) / 2, height - 7);
  }

  function drawPruningNetwork() {
    const { context, width, height } = prepare(pruningNetworkCanvas);
    const { count, points, edges } = layout;
    const radius = Math.min(width * .19, height * .32);
    const centers = [[width * .25, height * .5], [width * .75, height * .5]];
    const nodeRadius = count <= 60 ? 5 : 3.5;
    const at = (center, index) => [center[0] + points[index][0] * radius, center[1] + points[index][1] * radius];
    centers.forEach((center, side) => {
      const after = side === 1;
      context.lineWidth = .65;
      for (const [source, target] of edges) {
        const strength = after ? Math.min(fade[source], fade[target]) : 1;
        if (strength < .02) continue;
        const [x1, y1] = at(center, source), [x2, y2] = at(center, target);
        context.strokeStyle = `rgba(120,140,158,${.8 * strength})`;
        context.beginPath(); context.moveTo(x1, y1); context.lineTo(x2, y2); context.stroke();
      }
      for (let index = 0; index < count; index += 1) {
        const [x, y] = at(center, index), level = fade[index];
        if (after) {
          if (level < .98) { context.strokeStyle = `rgba(200,32,60,${.35 * (1 - level)})`; context.lineWidth = 1; context.beginPath(); context.arc(x, y, nodeRadius - 1, 0, Math.PI * 2); context.stroke(); }
          if (level < .02) continue;
          context.beginPath(); context.arc(x, y, nodeRadius * (.35 + .65 * level), 0, Math.PI * 2);
          context.fillStyle = mix(RED, TEAL, level, level); context.fill();
          context.strokeStyle = `rgba(255,255,255,${level})`; context.lineWidth = 1; context.stroke();
        } else {
          context.beginPath(); context.arc(x, y, nodeRadius, 0, Math.PI * 2);
          context.fillStyle = mix(RED, TEAL, level); context.fill(); context.strokeStyle = '#fff'; context.lineWidth = 1; context.stroke();
          if (level < .98) { context.strokeStyle = `rgba(127,23,40,${1 - level})`; context.lineWidth = 1.2; context.beginPath(); context.moveTo(x - 3, y - 3); context.lineTo(x + 3, y + 3); context.moveTo(x + 3, y - 3); context.lineTo(x - 3, y + 3); context.stroke(); }
        }
      }
    });
    context.font = '700 12px system-ui'; context.fillStyle = '#0b1826'; context.textAlign = 'center';
    context.fillText(`Before: N = ${count}`, centers[0][0], 18); context.fillText(`After DMP: N′ = ${keep.size}`, centers[1][0], 18);
    context.font = '12px system-ui'; context.fillStyle = '#14212f'; context.fillText('Red × = pruned', centers[0][0], height - 8); context.fillText('Retained sub-reservoir', centers[1][0], height - 8);
  }

  function drawPruningScores() {
    const { context, width, height } = prepare(pruningScoreCanvas);
    const g = active.first.g, scores = g.eta;
    const left = 48, right = width - 12, top = 18, bottom = height - 38;
    const maximum = g.ranked[0].score || 1;
    const barWidth = (right - left) / scores.length;
    for (let index = 0; index < scores.length; index += 1) {
      const barHeight = scores[index] / maximum * (bottom - top);
      context.fillStyle = mix(RED, TEAL, fade[index]);
      context.fillRect(left + index * barWidth + .4, bottom - barHeight, Math.max(1, barWidth - .8), barHeight);
    }
    context.strokeStyle = '#33465a'; context.lineWidth = 1; context.beginPath(); context.moveTo(left, top); context.lineTo(left, bottom); context.lineTo(right, bottom); context.stroke();
    context.font = '12px system-ui';
    if (keep.size < scores.length) {
      // Cutoff sits between the weakest retained and the strongest pruned score.
      const cutoff = (g.ranked[keep.size - 1].score + g.ranked[keep.size].score) / 2;
      const y = bottom - cutoff / maximum * (bottom - top);
      context.strokeStyle = '#0b1826'; context.setLineDash([5, 4]); context.beginPath(); context.moveTo(left, y); context.lineTo(right, y); context.stroke(); context.setLineDash([]);
      context.textAlign = 'right'; const labelWidth = context.measureText('cutoff').width + 8;
      context.fillStyle = 'rgba(255,255,255,.88)'; context.fillRect(right - labelWidth - 2, y - 17, labelWidth, 14);
      context.fillStyle = '#0b1826'; context.fillText('cutoff', right - 6, y - 6);
    }
    context.fillStyle = '#14212f'; context.textAlign = 'right'; context.fillText(maximum.toPrecision(3), left - 6, top + 4); context.fillText('0', left - 6, bottom + 4);
    context.fillStyle = '#0b1826'; context.textAlign = 'center'; context.fillText('Original neuron index i', (left + right) / 2, height - 7);
    context.save(); context.translate(13, (top + bottom) / 2); context.rotate(-Math.PI / 2); context.fillText('Importance ηᵢ', 0, 0); context.restore();
  }

  function drawPruningTrace() {
    const { context, width, height } = prepare(pruningTraceCanvas);
    const entries = [...trace.entries()].sort((a, b) => a[0] - b[0]);
    const left = 54, right = width - 24, top = 22, bottom = height - 38;
    const values = entries.flatMap(([, v]) => [v.Full, v.DMP, v.Random]).filter(Number.isFinite);
    let min = Math.min(...values), max = Math.max(...values);
    if (!values.length) { min = 0; max = 1; }
    const pad = Math.max(1e-4, (max - min) * .15); min -= pad; max += pad;
    const x = percent => left + percent / 80 * (right - left), y = value => bottom - (value - min) / (max - min) * (bottom - top);
    context.font = '12px system-ui'; context.lineWidth = 1;
    context.fillStyle = '#14212f';
    for (const value of niceTicks(min, max, 4)) {
      context.strokeStyle = '#cdd7e0'; context.beginPath(); context.moveTo(left, y(value)); context.lineTo(right, y(value)); context.stroke();
      context.textAlign = 'right'; context.fillText(tickText(value), left - 7, y(value) + 4);
    }
    context.textAlign = 'center';
    for (let percent = 0; percent <= 80; percent += 10) context.fillText(`${percent}%`, x(percent), bottom + 16);
    if (sweepWorker) { context.textAlign = 'right'; context.fillText('filling in the curve…', right, 13); }
    context.strokeStyle = 'rgba(200,32,60,.8)'; context.lineWidth = 2; context.beginPath(); context.moveTo(x(ratio), top); context.lineTo(x(ratio), bottom); context.stroke();
    const series = [['Full ESN', 'Full', '#174a85'], ['Random', 'Random', '#b26500'], ['DMP', 'DMP', '#04665f']];
    for (const [, key, color] of series) {
      context.strokeStyle = context.fillStyle = color; context.lineWidth = key === 'Full' ? 1.2 : 1.8;
      if (key === 'Full') {
        if (entries.length) { context.setLineDash([6, 4]); context.beginPath(); context.moveTo(left, y(entries[0][1].Full)); context.lineTo(right, y(entries[0][1].Full)); context.stroke(); context.setLineDash([]); }
        continue;
      }
      context.beginPath();
      entries.forEach(([percent, v], i) => { if (i) context.lineTo(x(percent), y(v[key])); else context.moveTo(x(percent), y(v[key])); });
      context.stroke();
      for (const [percent, v] of entries) { context.beginPath(); context.arc(x(percent), y(v[key]), percent === appliedRatio() ? 4.5 : 2.6, 0, Math.PI * 2); context.fill(); }
    }
    let legendX = left + 6;
    for (const [name, , color] of series) { context.fillStyle = color; context.fillRect(legendX, 8, 12, 3); context.fillStyle = '#14212f'; context.textAlign = 'left'; context.fillText(name, legendX + 17, 13); legendX += context.measureText(name).width + 34; }
    context.fillStyle = '#0b1826'; context.textAlign = 'center'; context.fillText('Pruning ratio', (left + right) / 2, height - 6);
    context.save(); context.translate(13, (top + bottom) / 2); context.rotate(-Math.PI / 2); context.fillText('Mean NRMSE', 0, 0); context.restore();
  }

  function updatePruningDiagnostics() {
    const count = layout.count;
    const pruned = [];
    for (let index = 0; index < count; index += 1) if (!keep.has(index)) pruned.push(index);
    byId('originalCount').textContent = String(count);
    byId('retainedCount').textContent = String(keep.size);
    byId('prunedCount').textContent = `${pruned.length} (${(100 * pruned.length / count).toFixed(1)}%)`;
    byId('prunedNodes').textContent = pruned.length ? pruned.map(index => `n${index + 1}`).join(', ') : 'None';
    const point = trace.get(appliedRatio());
    const synced = ratio === appliedRatio() && pending === null && !(worker && liveStarted);
    for (const [id, key] of [['nrmseFull', 'Full'], ['nrmseDMP', 'DMP'], ['nrmseRandom', 'Random']]) {
      byId(id).textContent = point ? point[key].toPrecision(4) : '—';
      byId(id).style.opacity = synced || key === 'Full' ? '1' : '.45';
    }
    pruneNote.textContent = synced ? `Live · every plot below shows ${ratio}% pruning` : `Recomputing all plots for ${ratio}%…`;
    drawPruningNetwork(); drawPruningScores(); drawPruningTrace();
  }

  function updateReadout(time) {
    const run = active.first.runs.Full;
    const count = layout.count;
    const safeTime = Math.min(run.T - 1, Math.max(0, time));
    let meanState = 0;
    for (let i = 0; i < count; i += 1) meanState += run.X[safeTime * count + i];
    meanState /= count;
    const channel = selectedChannel();
    const predictionIndex = time - active.d.b;
    const prediction = predictionIndex >= 0 ? active.first.runs.DMP.pred[channel][predictionIndex] : undefined;
    const channelName = active.d.p > 1 ? channelNames[channel] : 'u₁';
    byId('liveTime').textContent = String(time);
    byId('liveInputLabel').textContent = `Input ${channelName}(t)`;
    byId('liveForecastLabel').textContent = `DMP ${channelName} forecast`;
    byId('liveInput').textContent = active.d.rows[Math.min(time, active.d.rows.length - 1)][channel].toFixed(4);
    byId('liveMeanState').textContent = meanState.toFixed(4);
    byId('liveForecast').textContent = Number.isFinite(prediction) ? prediction.toFixed(4) : 'training';
  }

  function setTime(value) {
    const max = Number(legacySlider.max) || 0;
    const time = Math.max(0, Math.min(max, Math.round(value)));
    legacySlider.value = String(time);
    legacySlider.oninput();
    liveSlider.value = String(time);
    dirty = true;
  }

  // Single animation loop: redraw only what changed.
  function frame(now) {
    requestAnimationFrame(frame);
    if (!active) return;
    const resultChanged = active !== lastResult;
    if (resultChanged) { lastResult = active; onResult(); }
    stepAnimation(now);
    pump();
    const busy = pending !== null || Boolean(worker && liveStarted);
    const busyChanged = busy !== lastBusy;
    lastBusy = busy;
    const fading = stepFade();
    const time = Number(legacySlider.value);
    const all = resultChanged || dirty;
    dirty = false;
    if (all || fading || time !== lastTime) {
      lastTime = time;
      liveSlider.max = legacySlider.max;
      liveSlider.value = String(time);
      drawSignal(time); drawStates(time); updateReadout(time);
    }
    if (all || fading || busyChanged) updatePruningDiagnostics();
    playButton.textContent = playing ? 'Pause' : 'Play';
  }

  function scrub(event) {
    if (!active) return;
    const rect = signalCanvas.getBoundingClientRect();
    const left = 54, right = rect.width - 14;
    const fraction = Math.max(0, Math.min(1, (event.clientX - rect.left - left) / Math.max(1, right - left)));
    setTime(fraction * (active.d.rows.length - 1));
  }

  signalCanvas.addEventListener('pointerdown', event => { signalCanvas.setPointerCapture(event.pointerId); scrub(event); });
  signalCanvas.addEventListener('pointermove', event => { if (event.buttons) scrub(event); });
  liveSlider.addEventListener('input', () => setTime(Number(liveSlider.value)));
  byId('stepBack').addEventListener('click', () => setTime(Number(legacySlider.value) - 1));
  byId('stepForward').addEventListener('click', () => setTime(Number(legacySlider.value) + 1));
  playButton.addEventListener('click', () => { legacyPlay.click(); playButton.textContent = playing ? 'Pause' : 'Play'; });
  byId('liveSpeed').addEventListener('change', () => { byId('speed').value = byId('liveSpeed').value; });
  channelSelect.addEventListener('change', () => { dirty = true; });

  pruneSlider.addEventListener('input', () => { stopAnimation(); requestRatio(Number(pruneSlider.value)); });
  // Typing in the settings panel: mirror it here straight away; app.js runs the recompute.
  pruneInput.addEventListener('input', () => { if (pruneInput.checkValidity() && pruneInput.value !== '') { stopAnimation(); pending = null; showRatio(Math.round(Number(pruneInput.value))); } });
  animateButton.addEventListener('click', () => {
    if (animation) { stopAnimation(); return; }
    if (!active) return;
    const target = Number(pruneSlider.value) >= 5 ? Number(pruneSlider.value) : 50;
    animation = { from: 0, to: target, start: performance.now() + 350, duration: Math.max(2200, Math.min(7000, target * 110)) };
    animateButton.textContent = 'Stop';
    requestRatio(0);
  });

  byId('presetUni').addEventListener('click', () => {
    byId('dataset').value = 'mackey'; byId('dataset').dispatchEvent(new Event('change'));
    byId('mode').value = 'uni'; byId('mode').dispatchEvent(new Event('change'));
    byId('presetUni').classList.add('active'); byId('presetMulti').classList.remove('active');
  });
  byId('presetMulti').addEventListener('click', () => {
    byId('dataset').value = 'lorenz'; byId('dataset').dispatchEvent(new Event('change'));
    byId('mode').value = 'multi'; byId('mode').dispatchEvent(new Event('change'));
    byId('presetMulti').classList.add('active'); byId('presetUni').classList.remove('active');
  });
  byId('dataset').addEventListener('change', () => {
    const multi = byId('dataset').value === 'lorenz';
    if (multi) byId('mode').value = 'multi';
    byId('presetMulti').classList.toggle('active', multi);
    byId('presetUni').classList.toggle('active', !multi);
  });
  // Download / record buttons for the live-monitor canvases (helpers live in app.js).
  const pruningHooks = { noPlay: true, duration: 12000, start: () => { if (!animation) animateButton.click(); }, done: () => !animation && performance.now() - animationEnded > 1200 };
  const now = () => Number(legacySlider.value);
  for (const [canvas, title, draw, hooks] of [
    [signalCanvas, 'Live signal and forecast', () => drawSignal(now())], [stateCanvas, 'Reservoir activation at t', () => drawStates(now())],
    [pruningNetworkCanvas, 'Before and after pruning', drawPruningNetwork, pruningHooks], [pruningScoreCanvas, 'Neuron importance', drawPruningScores, pruningHooks],
    [pruningTraceCanvas, 'Forecast error vs pruning ratio', drawPruningTrace, pruningHooks]
  ]) {
    // Redraw at k× for export, copy the pixels, then restore the on-screen resolution.
    const hires = k => {
      if (!active || !layout) return canvas;
      exportScale = k; draw();
      const copy = document.createElement('canvas'); copy.width = canvas.width; copy.height = canvas.height; copy.getContext('2d').drawImage(canvas, 0, 0);
      exportScale = 0; draw();
      return copy;
    };
    canvas.after(plotTools(title, canvas, { animated: true, hooks, hires }));
  }

  window.addEventListener('resize', () => { dirty = true; });
  requestAnimationFrame(frame);
})();
