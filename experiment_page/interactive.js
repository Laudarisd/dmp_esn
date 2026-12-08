(() => {
  const byId = id => document.getElementById(id);
  const signalCanvas = byId('liveSignalCanvas');
  const stateCanvas = byId('liveStateCanvas');
  const liveSlider = byId('liveTimeSlider');
  const legacySlider = byId('time');
  const playButton = byId('livePlay');
  const legacyPlay = byId('play');
  let lastTime = -1;
  let lastResult = null;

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
    const forecast = active.first.runs.DMP.pred[0];
    const truth = active.first.runs.Full.truth[0];
    const start = active.d.b;
    const observed = rows.map((row, index) => [index, row[0]]);
    const predicted = forecast.map((value, index) => [start + index, value]);
    const values = observed.map(point => point[1]).concat(forecast, truth).filter(Number.isFinite);
    const min = Math.min(...values), max = Math.max(...values), pad = Math.max(.08, (max - min) * .08);
    const map = axes(context, width, height, min - pad, max + pad, rows.length - 1);
    line(context, observed, map, '#173e6b', 1.5);
    line(context, predicted, map, '#087f78', 2.1);
    context.strokeStyle = '#e0475b'; context.lineWidth = 2; context.beginPath(); context.moveTo(map.x(time), map.top); context.lineTo(map.x(time), map.bottom); context.stroke();
    context.fillStyle = '#173e6b'; context.fillRect(map.left + 6, map.top + 5, 12, 3); context.fillStyle = '#5b6c80'; context.textAlign = 'left'; context.fillText('Observed', map.left + 23, map.top + 10);
    context.fillStyle = '#087f78'; context.fillRect(map.left + 92, map.top + 5, 12, 3); context.fillStyle = '#5b6c80'; context.fillText('DMP forecast', map.left + 109, map.top + 10);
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

  function updateReadout(time) {
    if (!active) return;
    const run = active.first.runs.Full;
    const count = active.first.models.Full.N;
    const safeTime = Math.min(run.T - 1, Math.max(0, time));
    let meanState = 0;
    for (let i = 0; i < count; i += 1) meanState += run.X[safeTime * count + i];
    meanState /= count;
    const predictionIndex = time - active.d.b;
    const prediction = predictionIndex >= 0 ? active.first.runs.DMP.pred[0][predictionIndex] : undefined;
    byId('liveTime').textContent = String(time);
    byId('liveInput').textContent = active.d.rows[Math.min(time, active.d.rows.length - 1)][0].toFixed(4);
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
    lastTime = time; lastResult = active;
    liveSlider.max = legacySlider.max;
    liveSlider.value = String(time);
    drawSignal(time); drawStates(time); updateReadout(time);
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
  window.addEventListener('resize', () => render(true));
  requestAnimationFrame(() => render());
})();
