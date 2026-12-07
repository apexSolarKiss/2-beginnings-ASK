'use strict';

(() => {
  const data = window.BASIN_STUDY;
  const el = id => document.getElementById(id);
  if (window.location.protocol === 'file:') el('making-link').href = 'making/index.html';
  const catalog = window.BASIN_PALETTES;
  const original = catalog.mappings[0];
  const colorHistory = [];
  let mapping = original;
  const sourceColors = {plus: '#0571B0', minus: '#F4A582', escape: '#FFFFFF', unresolved: '#939393', failure: '#151515'};
  const className = {1: 'plus', 255: 'minus', 0: 'unresolved', 2: 'escape', 3: 'failure'};
  let mode = 'plate';

  function decode(field) {
    const labels = Uint8Array.from(atob(field.labels), char => char.charCodeAt(0));
    if (labels.length !== field.n * field.n) throw new Error('Field size mismatch');
    return {n: field.n, labels};
  }

  const parentField = decode(data.parent);
  const insetField = decode(data.inset);

  function raster(field, palette, reflect) {
    const source = field.labels;
    const n = field.n;
    const canvas = document.createElement('canvas');
    const size = reflect ? 2 * n - 1 : n;
    canvas.width = canvas.height = size;
    const context = canvas.getContext('2d');
    const pixels = context.createImageData(size, size);
    const rgb = Object.fromEntries(Object.entries(palette).map(([key, hex]) =>
      [key, [1, 3, 5].map(offset => parseInt(hex.slice(offset, offset + 2), 16))]));
    for (let row = 0; row < size; row++) {
      const iy = reflect ? Math.abs(n - 1 - row) : n - 1 - row;
      for (let col = 0; col < size; col++) {
        const ix = reflect ? Math.abs(col - n + 1) : col;
        const color = rgb[className[source[iy * n + ix]]];
        const target = (row * size + col) * 4;
        pixels.data[target] = color[0];
        pixels.data[target + 1] = color[1];
        pixels.data[target + 2] = color[2];
        pixels.data[target + 3] = 255;
      }
    }
    context.putImageData(pixels, 0, 0);
    return canvas;
  }

  function prepareFields(palette) {
    return {parent: raster(parentField, palette, true), inset: raster(insetField, palette, false)};
  }

  function preparePlate(pairing) {
    return prepareFields({plus: pairing.plus, minus: pairing.minus, escape: '#FFFFFF', unresolved: '#FFFFFF', failure: '#FFFFFF'});
  }

  const images = {source: prepareFields(sourceColors), plate: preparePlate(original)};

  function mapPoint(box, bounds, [x, y]) {
    return [box.x + (x - bounds[0]) / (bounds[1] - bounds[0]) * box.w,
      box.y + (bounds[3] - y) / (bounds[3] - bounds[2]) * box.h];
  }

  function crosshair(ctx, x, y) {
    for (const [width, color] of [[5, 'white'], [2, '#1F2132']]) {
      ctx.lineWidth = width;
      ctx.strokeStyle = color;
      ctx.beginPath(); ctx.arc(x, y, 10, 0, Math.PI * 2); ctx.stroke();
    }
  }

  function annotate(ctx, parent, inset) {
    const bounds = [-4, 4, -5, 5];
    const zoom = data.inset.bounds;
    const leftTop = mapPoint(parent, bounds, [zoom[0], zoom[3]]);
    const rightBottom = mapPoint(parent, bounds, [zoom[1], zoom[2]]);
    const dw = rightBottom[0] - leftTop[0], dh = rightBottom[1] - leftTop[1];
    for (const [width, color] of [[6, 'white'], [2.5, '#1F2132']]) {
      ctx.lineWidth = width; ctx.strokeStyle = color;
      ctx.strokeRect(leftTop[0], leftTop[1], dw, dh);
    }
    // The two starts may lie within a screen pixel of each other. Mark their
    // common location and print their coordinates in the control panel.
    const mid = [0, 1].map(i => (data.pair[0].xy[i] + data.pair[1].xy[i]) / 2);
    crosshair(ctx, ...mapPoint(inset, zoom, mid));
    ctx.fillStyle = '#1F2132'; ctx.font = '21px monospace';
    ctx.fillText('Parent   x −4…4   y −5…5', parent.x, 935);
    ctx.font = '18px monospace';
    ctx.fillText('P+ blue   P− orange   escape white', parent.x, 963);
    ctx.font = '21px monospace';
    ctx.fillText('Inset    x 1…3    y 1…3', inset.x, 950);
    ctx.font = '17px monospace';
    const [a, b] = data.pair;
    ctx.fillText('A ' + a.xy[0].toFixed(7) + ' → ' + a.outcome +
      '    B ' + b.xy[0].toFixed(7) + ' → ' + b.outcome +
      '    y ' + a.xy[1].toFixed(7) + '    Δ ' + data.distance.toFixed(7), inset.x, 976);
  }

  // Layout uses physical parameter-space aspect ratios for both fields.
  // Borders, labels and pair landmarks belong only to the source view.
  function render(ctx, width, height) {
    ctx.fillStyle = '#FFFFFF'; ctx.fillRect(0, 0, width, height);
    const scale = Math.min(width / 1800, height / 1000);
    ctx.save();
    ctx.translate((width - 1800 * scale) / 2, (height - 1000 * scale) / 2);
    ctx.scale(scale, scale);
    const parent = {x: 83, y: 93, w: 646.4, h: 808};
    const inset = {x: 839, y: 70, w: 854, h: 854};
    ctx.imageSmoothingEnabled = false;
    for (const [field, box] of [['parent', parent], ['inset', inset]]) {
      ctx.drawImage(images[mode][field], box.x, box.y, box.w, box.h);
    }
    if (mode === 'source') annotate(ctx, parent, inset);
    ctx.restore();
  }

  function display() {
    const source = mode === 'source';
    const focus = document.activeElement;
    el('inst').dataset.mapping = mapping.id;
    el('recolor').hidden = source;
    el('palette-controls').hidden = source;
    el('pair-record').hidden = !source;
    el('undo-color').disabled = colorHistory.length === 0;
    el('original-colors').disabled = mapping === original;
    if (!source && (focus === el('undo-color') || focus === el('original-colors')) && focus.disabled) {
      el('recolor').focus({preventScroll: true});
    }
    el('plus-chip').style.backgroundColor = mapping.plus;
    el('minus-chip').style.backgroundColor = mapping.minus;
    el('plus-label').textContent = 'P+ · ' + mapping.plusName;
    el('minus-label').textContent = 'P− · ' + mapping.minusName;
    el('plus-chip').parentElement.title = 'P+ ' + mapping.plus;
    el('minus-chip').parentElement.title = 'P− ' + mapping.minus;
    el('mode-note').textContent = source
      ? 'Blue indicates P+, orange P−, white numerical escape, grey finite unresolved and near-black numerical failure. The square locates the inset. The ring locates the checked pair.'
      : mapping.plusName + ' and ' + mapping.minusName.toLowerCase() + ' carry across both fields. White marks numerical escape and the ground. The parent reflects across both axes.';
    el('status').textContent = (source ? 'Computed field' : 'Derived diptych') + ' · ' + data.parent.n + ' × ' + data.parent.n + ' starts per grid';
    el('coordinates').textContent = data.pair.map((p, i) =>
      (i === 0 ? 'A   ' : 'B   ') + p.xy.map(x => x.toPrecision(9)).join(', ') + '   ' + p.outcome
    ).join('\n') + '\nSeparation   ' + data.distance.toPrecision(7);
    el('canvas').setAttribute('aria-label', source
      ? 'Computed source fields. A box in the parent marks the independently sampled detail at right. The adjacent starts and their destinations are listed in the controls.'
      : '2 beginnings. A bilateral parent field at left and its larger, independently computed detail at right. P+ is ' + mapping.plusName.toLowerCase() + ', P− is ' + mapping.minusName.toLowerCase() + ', and white is escape and ground.');
  }

  const instrument = INSTRUMENT.create({
    root: el('inst'), pin: el('pin'), stage: el('fit'), canvas: el('canvas'),
    render, frame: 'wide', name: '2-beginnings', fileSuffix: () => mode === 'source' ? 'source' : 'plate-v' + catalog.version + '-' + mapping.id
  });
  instrument.bind({frame: el('frame-options'),
    size: el('save-size'), fullWindow: el('window-button'),
    fullscreen: [el('fullscreen'), el('fullscreen-bar')], exit: el('exit-view'), panelToggle: el('panel-toggle')});
  // Paint and name the export during the click. Later palette or view changes
  // cannot affect that canvas while its PNG encoder is running.
  el('save').addEventListener('click', () => {
    if (instrument.state().busy) return;
    instrument.exportPNG({defer: false}).catch(() => { /* announced by the error listener */ });
  });
  instrument.on('change', state => {
    if (state.busy) el('save').setAttribute('aria-busy', 'true');
    else el('save').removeAttribute('aria-busy');
  });
  document.querySelectorAll('input[name="mode"]').forEach(input => {
    input.addEventListener('change', () => { mode = input.value; display(); instrument.redraw(); });
  });
  function applyMapping(next) {
    const prepared = preparePlate(next);
    mapping = next;
    images.plate = prepared;
    display();
    instrument.redraw();
  }

  function choose(next) {
    if (mode !== 'plate' || next === mapping) return;
    colorHistory.push(mapping);
    applyMapping(next);
  }

  function recolor() {
    if (mode !== 'plate') return;
    const eligible = catalog.mappings.filter(pairing => pairing !== mapping);
    choose(eligible[Math.floor(Math.random() * eligible.length)]);
  }

  el('recolor').addEventListener('click', recolor);
  el('undo-color').addEventListener('click', () => {
    if (mode === 'plate' && colorHistory.length) applyMapping(colorHistory.pop());
  });
  el('original-colors').addEventListener('click', () => choose(original));
  document.addEventListener('keydown', event => {
    if (mode !== 'plate' || event.defaultPrevented || event.repeat || event.isComposing ||
        event.altKey || event.ctrlKey || event.metaKey || event.shiftKey || event.key.toLowerCase() !== 'r') return;
    const control = 'input, textarea, select, button, label, a[href], summary, [contenteditable], [role="button"], [role="tab"], [role="textbox"], [role="combobox"], [role="slider"], [role="menuitem"]';
    if (event.target instanceof Element && event.target.closest(control)) return;
    event.preventDefault();
    recolor();
  });
  display();
  instrument.on('error', event => { el('status').textContent = 'Export failed. ' + String(event.message || event); });
})();
