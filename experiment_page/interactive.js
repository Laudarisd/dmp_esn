(() => {
  const byId = id => document.getElementById(id);
  const signalCanvas = byId('liveSignalCanvas');
  const stateCanvas = byId('liveStateCanvas');
  const pruningNetworkCanvas = byId('pruningNetworkCanvas');
  const pruningScoreCanvas = byId('pruningScoreCanvas');
  const liveSlider = byId('liveTimeSlider');
  const legacySlider = byId('time');
  const playButton = byId('livePlay');
  const legacyPlay = byId('play');
  const channelSelect = byId('liveChannel');
  let lastTime = -1;
  let lastResult = null;

  const channelNames = ['X', 'Y', 'Z'];
  const channelColors = ['#173e6b', '#b26a24', '#7652a8'];
  const selectedChannel = () => Math.min(Number(channelSelect.value) || 0, active ? active.d.p - 1 : 0);

  function prepare(canvas) {
    const rect = canvas.getBoundingClientRect();
    const ratio = window.devicePixelRatio || 1;
    const width = Math.max(320, rect.width);
    const height = Math.max(190, rect.height);
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    const context = canvas.getContext('2d');
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, width, height);
    return { context, width, height };
  }

  function axes(context, width, height, yMin, yMax, xMax) {
    const left = 54, right = width - 14, top = 12, bottom = height - 38;
    context.font = '11px system-ui';
    context.strokeStyle = '#dce5ec';
    context.fillStyle = '#5b6c80';
    context.lineWidth = 1;
    for (let i = 0; i <= 4; i += 1) {
      const y = top + (bottom - top) * i / 4;
      const value = yMax - (yMax - yMin) * i / 4;
      context.beginPath(); context.moveTo(left, y); context.lineTo(right, y); context.stroke();
      context.textAlign = 'right'; context.fillText(value.toFixed(2), left - 7, y + 4);
      const x = left + (right - left) * i / 4;
      context.textAlign = 'center'; context.fillText(Math.round(xMax * i / 4), x, bottom + 16);
    }
    context.fillStyle = '#10253f';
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

  function drawSignal(time) {
    const { context, width, height } = prepare(signalCanvas);
    if (!active) return;
    const rows = active.d.rows;
    const channel = selectedChannel();
    const forecast = active.first.runs.DMP.pred[channel];
    const truth = active.first.runs.Full.truth[channel];
    const start = active.d.b;
    const predicted = forecast.map((value, index) => [start + index, value]);
    const observedSeries = Array.from({ length: active.d.p }, (_, k) => rows.map((row, index) => [index, row[k]]));
    const values = observedSeries.flatMap(series => series.map(point => point[1])).concat(forecast, truth).filter(Number.isFinite);
    const min = Math.min(...values), max = Math.max(...values), pad = Math.max(.08, (max - min) * .08);
    const map = axes(context, width, height, min - pad, max + pad, rows.length - 1);
    observedSeries.forEach((series, k) => line(context, series, map, channelColors[k], k === channel ? 1.9 : 1.15));
    line(context, predicted, map, '#087f78', 2.1);
    context.strokeStyle = '#e0475b'; context.lineWidth = 2; context.beginPath(); context.moveTo(map.x(time), map.top); context.lineTo(map.x(time), map.bottom); context.stroke();
    let legendX = map.left + 6;
    observedSeries.forEach((_, k) => { context.fillStyle = channelColors[k]; context.fillRect(legendX, map.top + 5, 12, 3); context.fillStyle = '#5b6c80'; context.textAlign = 'left'; const name = active.d.p > 1 ? channelNames[k] : 'u₁'; context.fillText(name, legendX + 17, map.top + 10); legendX += 43; });
    context.fillStyle = '#087f78'; context.fillRect(legendX, map.top + 5, 12, 3); context.fillStyle = '#5b6c80'; context.fillText('DMP forecast', legendX + 17, map.top + 10);
  }

  function drawStates(time) {
    const { context, width, height } = prepare(stateCanvas);
    if (!active) return;
    const run = active.first.runs.Full;
    const count = active.first.models.Full.N;
    const safeTime = Math.min(run.T - 1, Math.max(0, time));
    const values = Array.from({ length: count }, (_, i) => run.X[safeTime * count + i]);
    const retained = new Set(active.first.g.keptIndices);
    const left = 47, right = width - 12, top = 16, bottom = height - 38, zero = (top + bottom) / 2;
    context.strokeStyle = '#dce5ec'; context.beginPath(); context.moveTo(left, zero); context.lineTo(right, zero); context.stroke();
    const bar = (right - left) / count;
    values.forEach((value, index) => {
      const magnitude = Math.min(1, Math.abs(value)) * (bottom - top) / 2;
      context.fillStyle = retained.has(index) ? '#087f78' : '#a8b5c2';
      context.fillRect(left + index * bar + .5, value >= 0 ? zero - magnitude : zero, Math.max(1, bar - 1), magnitude);
    });
    context.font = '11px system-ui'; context.fillStyle = '#5b6c80'; context.textAlign = 'right'; context.fillText('+1', left - 6, top + 4); context.fillText('0', left - 6, zero + 4); context.fillText('−1', left - 6, bottom + 4);
    context.fillStyle = '#10253f'; context.textAlign = 'center'; context.fillText('Neuron index i', (left + right) / 2, height - 7);
  }

  function drawPruningNetwork() {
    const { context, width, height } = prepare(pruningNetworkCanvas);
    if (!active) return;
    const model = active.first.models.Full;
    const count = model.N;
    const retained = new Set(active.first.g.keptIndices);
    const radius = Math.min(width * .19, height * .32);
    const centers = [[width * .25, height * .5], [width * .75, height * .5]];
    const points = Array.from({ length: count }, (_, index) => {
      const r = radius * Math.sqrt((index + .5) / count);
      const angle = index * 2.399963;
      return [r * Math.cos(angle), r * Math.sin(angle)];
    });
    const edges = [];
    for (let target = 0; target < count; target += 1) for (let source = 0; source < count; source += 1) {
      const value = model.W[target * count + source];
      if (value) edges.push([source, target, Math.abs(value)]);
    }
    edges.sort((a, b) => b[2] - a[2]);
    function network(center, after) {
      context.strokeStyle = '#d6e0e8'; context.lineWidth = .65;
      for (const [source, target] of edges.slice(0, Math.min(edges.length, count * 3))) {
        if (after && (!retained.has(source) || !retained.has(target))) continue;
        context.beginPath(); context.moveTo(center[0] + points[source][0], center[1] + points[source][1]); context.lineTo(center[0] + points[target][0], center[1] + points[target][1]); context.stroke();
      }
      points.forEach(([x, y], index) => {
        if (after && !retained.has(index)) return;
        const kept = retained.has(index);
        context.beginPath(); context.arc(center[0] + x, center[1] + y, count <= 60 ? 5 : 3.5, 0, Math.PI * 2);
        context.fillStyle = kept ? '#087f78' : '#e0475b'; context.fill(); context.strokeStyle = '#fff'; context.lineWidth = 1; context.stroke();
        if (!after && !kept) { context.strokeStyle = '#7f1728'; context.lineWidth = 1.2; context.beginPath(); context.moveTo(center[0] + x - 3, center[1] + y - 3); context.lineTo(center[0] + x + 3, center[1] + y + 3); context.moveTo(center[0] + x + 3, center[1] + y - 3); context.lineTo(center[0] + x - 3, center[1] + y + 3); context.stroke(); }
      });
    }
    network(centers[0], false); network(centers[1], true);
    context.font = '700 12px system-ui'; context.fillStyle = '#10253f'; context.textAlign = 'center';
    context.fillText(`Before: N = ${count}`, centers[0][0], 18); context.fillText(`After DMP: N′ = ${retained.size}`, centers[1][0], 18);
    context.font = '11px system-ui'; context.fillStyle = '#5b6c80'; context.fillText('Red × = pruned', centers[0][0], height - 8); context.fillText('Retained sub-reservoir', centers[1][0], height - 8);
  }

  function drawPruningScores() {
    const { context, width, height } = prepare(pruningScoreCanvas);
    if (!active) return;
    const scores = Array.from(active.first.g.eta);
    const retained = new Set(active.first.g.keptIndices);
    const left = 48, right = width - 12, top = 18, bottom = height - 38;
    const maximum = Math.max(...scores) || 1;
    const barWidth = (right - left) / scores.length;
    scores.forEach((score, index) => {
      const barHeight = score / maximum * (bottom - top);
      context.fillStyle = retained.has(index) ? '#087f78' : '#e0475b';
      context.fillRect(left + index * barWidth + .4, bottom - barHeight, Math.max(1, barWidth - .8), barHeight);
    });
    context.strokeStyle = '#a9b8c5'; context.beginPath(); context.moveTo(left, top); context.lineTo(left, bottom); context.lineTo(right, bottom); context.stroke();
    context.font = '11px system-ui'; context.fillStyle = '#5b6c80'; context.textAlign = 'right'; context.fillText(maximum.toPrecision(3), left - 6, top + 4); context.fillText('0', left - 6, bottom + 4);
    context.fillStyle = '#10253f'; context.textAlign = 'center'; context.fillText('Original neuron index i', (left + right) / 2, height - 7);
    context.save(); context.translate(13, (top + bottom) / 2); context.rotate(-Math.PI / 2); context.fillText('Importance ηᵢ', 0, 0); context.restore();
  }

  function updatePruningDiagnostics() {
    if (!active) return;
    const count = active.first.models.Full.N;
    const retained = new Set(active.first.g.keptIndices);
    const pruned = Array.from({ length: count }, (_, index) => index).filter(index => !retained.has(index));
    byId('originalCount').textContent = String(count);
    byId('retainedCount').textContent = String(retained.size);
    byId('prunedCount').textContent = `${pruned.length} (${(100 * pruned.length / count).toFixed(1)}%)`;
    byId('prunedNodes').textContent = pruned.length ? pruned.map(index => `n${index + 1}`).join(', ') : 'None';
    drawPruningNetwork(); drawPruningScores();
  }

  function updateReadout(time) {
    if (!active) return;
    const run = active.first.runs.Full;
    const count = active.first.models.Full.N;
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
    render(true);
  }

  function render(force = false) {
    if (!active) {
      requestAnimationFrame(() => render());
      return;
    }
    const time = Number(legacySlider.value);
    if (!force && time === lastTime && active === lastResult) {
      requestAnimationFrame(() => render());
      return;
    }
    const resultChanged = active !== lastResult;
    if (resultChanged) {
      const names = active.d.p > 1 ? channelNames.slice(0, active.d.p) : ['u₁'];
      channelSelect.innerHTML = names.map((name, index) => `<option value="${index}">${name}</option>`).join('');
    }
    lastTime = time; lastResult = active;
    liveSlider.max = legacySlider.max;
    liveSlider.value = String(time);
    drawSignal(time); drawStates(time); updateReadout(time);
    if (resultChanged || force) updatePruningDiagnostics();
    playButton.textContent = playing ? 'Pause' : 'Play';
    requestAnimationFrame(() => render());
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
  channelSelect.addEventListener('change', () => render(true));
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
  window.addEventListener('resize', () => render(true));
  requestAnimationFrame(() => render());
})();
