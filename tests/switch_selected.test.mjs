import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const source = readFileSync(new URL('../js/switch-selected.js', import.meta.url), 'utf8');

async function load() {
  const head = { children: [], append(...added) { this.children.push(...added); } };
  const canvas = { graph: { nodes: [] }, inner_text_font: 'normal 12px Arial', low_quality: false, setDirty() {} };
  const types = {};
  const listeners = {};
  const byId = {};
  const app = {
    canvas,
    rootGraph: { id: 'open-tab' },
    registerExtension(extension) {
      extension.setup();
      for (const name of ['ImpactSwitch', 'LatentSwitch', 'SEGSSwitch', 'ImpactInversedSwitch', 'ImpactMakeAnyList']) {
        types[name] = function () {};
        extension.beforeRegisterNodeDef(types[name], { name });
      }
    },
  };
  let nextFrame;
  const context = vm.createContext({
    document: { createElement: () => ({ textContent: '' }), head },
    requestAnimationFrame(callback) { nextFrame = callback; },
    LiteGraph: { NODE_SELECTED_TITLE_COLOR: '#FFF' },
  });
  const imports = {
    '../../scripts/app.js': { app },
    '../../scripts/api.js': { api: { addEventListener(name, listener) { listeners[name] = listener; } } },
    './switch-none.js': { nodeOf: id => byId[id] },
  };
  const module = new vm.SourceTextModule(source, { context });
  await module.link(specifier => new vm.SyntheticModule(Object.keys(imports[specifier]), function () {
    for (const [key, value] of Object.entries(imports[specifier])) this.setExport(key, value);
  }, { context }));
  await module.evaluate();

  const slotY = index => 30 + 20 * index;
  let nextLink = 1;
  function add(type, id, names, select, { linked = [], collapsed = false, labels = {}, outputs = ['IMAGE', 'selected_label', 'selected_index'] } = {}) {
    const label = name => labels[name] ? { label: labels[name] } : {};
    const node = Object.assign(Object.create(types[type].prototype), {
      id, type, collapsed, pos: [100, 200], size: [300, 260],
      inputs: names.map(name => ({ name, link: linked.includes(name) ? nextLink++ : null, ...label(name) })),
      widgets: [{ name: 'select', value: select }, { name: 'sel_mode', value: false }],
      outputs: outputs.map(name => ({ name, links: linked.includes(name) ? [nextLink++] : null, ...label(name) })),
      getInputPos(index) { return [this.pos[0], this.pos[1] + slotY(index)]; },
      getOutputPos(index) { return [this.pos[0] + this.size[0], this.pos[1] + slotY(index)]; },
      setDirtyCanvas() {},
    });
    canvas.graph.nodes.push(node);
    byId[id] = node;
    return node;
  }

  function bars(node) {
    const drawn = [];
    let rect, origin = 0, direction = 1;
    const ctx = {
      globalAlpha: 1, save() {}, restore() {}, beginPath() {},
      translate(x) { origin += direction * x; }, scale(x) { direction *= x; },
      measureText: text => ({ width: [...text].length * 7 }),
      roundRect(x, y, width, height) { rect = [direction > 0 ? origin + x : origin - x - width, y, width, height]; },
      fill() { drawn.push([rect, this.globalAlpha]); },
    };
    node.onDrawForeground?.(ctx);
    const width = slot => [...(slot.label ?? slot.name)].length * 7;
    const sends = node.type === 'ImpactInversedSwitch';
    const [own, facing] = sends ? [node.outputs, node.inputs] : [node.inputs, node.outputs];
    const longest = Math.max(...own.filter(slot => sends || /^input\d+$/.test(slot.name)).map(width));
    const marks = [];
    for (let i = 0; i < drawn.length; i += 2) {
      const [[tintRect, tint], [barRect, bar]] = [drawn[i], drawn[i + 1]];
      const index = own.findIndex((_, slot) => slotY(slot) === barRect[1] + 9);
      const look = bar === 1 && tint === 0.12 ? 'solid' : bar === 0.6 && tint === 0.08 ? 'weak' : `bar ${bar}, tint ${tint}`;
      const facingLabel = facing[index] ? node.size[0] - 10 - width(facing[index]) : Infinity;
      const column = Math.min(10 + longest + 6, facingLabel - 6 - 5);
      const top = slotY(index) - 9;
      const [tintX, barX] = sends ? [node.size[0] - column - 5, node.size[0] - column - 5] : [4, column];
      assert.deepEqual([tintRect.slice(0, 4), barRect.slice(0, 4)], [[tintX, top, column + 1, 18], [barX, top, 5, 18]]);
      marks.push([index, own[index].label ?? own[index].name, look]);
    }
    return marks;
  }

  function rows() {
    nextFrame();
    const css = head.children[0].textContent;
    return Array.from(css.matchAll(/\.lg-slot--(\w+):has\(\[data-slot-key="([^"]+)"\]\) \{[^}]*color-mix\(in srgb, var\(--fg-color\) ([\d.]+)%[^}]*\}\n[^\n]*::after \{[^}]*(left|right): calc\(100% - 2px\);[^}]*opacity: ([\d.]+);/g),
      ([, row, key, tint, edge, bar]) => {
        // An input row starts at the left edge of the node and its bar stands after it; an output row ends at the right edge and its bar stands before it.
        assert.deepEqual([row, edge], key.includes('-out-') ? ['output', 'right'] : ['input', 'left']);
        return [key, bar === '1' && tint === '12' ? 'solid' : bar === '0.6' && tint === '8' ? 'weak' : `bar ${bar}, tint ${tint}`];
      });
  }

  const send = (name, detail) => listeners[name]({ detail });
  return { add, bars, rows, send, canvas };
}

const SLOTS = ['input1', 'select', 'sel_mode', 'input2', 'input3', 'input4'];
const LINKED = ['input1', 'input2', 'input3'];

test('select names an input: its row is tinted and ends in a solid bar, on the canvas and in Nodes 2.0', async () => {
  const page = await load();
  const node = page.add('ImpactSwitch', 5, SLOTS, 2);
  assert.deepEqual(page.bars(node), [[3, 'input2', 'solid']]);
  assert.deepEqual(page.rows(), [['5-in-3', 'solid']]);
});

test('the bar stands 6 px after the longest input label, also a hand label with emoji, whichever input is selected', async () => {
  const page = await load();
  const labels = { input1: '1️⃣ ENABLE ✅ the long one', input2: '2️⃣ DISABLE ❌' };
  const node = page.add('ImpactSwitch', 5, SLOTS, 1, { labels });
  assert.deepEqual(page.bars(node), [[0, '1️⃣ ENABLE ✅ the long one', 'solid']]);
  node.widgets[0].value = 3;
  assert.deepEqual(page.bars(node), [[4, 'input3', 'solid']]);
});

test('a node at its narrowest: on a row whose output label reaches into the column, the bar stops 6 px before that label', async () => {
  const page = await load();
  const node = page.add('ImpactSwitch', 5, ['input1', 'input2', 'input3', 'select', 'sel_mode', 'input4'], 2, { labels: { input1: 'a longer label' } });
  node.size[0] = 200;
  assert.deepEqual(page.bars(node), [[1, 'input2', 'solid']]);
  node.widgets[0].value = 4;
  assert.deepEqual(page.bars(node), [[5, 'input4', 'solid']]);
});

test('the bar follows the select widget', async () => {
  const page = await load();
  const node = page.add('ImpactSwitch', 5, SLOTS, 2);
  node.widgets[0].value = 3;
  assert.deepEqual(page.bars(node), [[4, 'input3', 'solid']]);
  assert.deepEqual(page.rows(), [['5-in-4', 'solid']]);
});

test('select is beyond the inputs: no bar', async () => {
  const page = await load();
  const node = page.add('ImpactSwitch', 5, SLOTS, 7);
  assert.deepEqual(page.bars(node), []);
  assert.deepEqual(page.rows(), []);
});

test('the inputs are numbered again after a link is removed: the bar is on the input that now has the number', async () => {
  const page = await load();
  const node = page.add('ImpactSwitch', 5, SLOTS, 2);
  node.inputs.splice(3, 1);
  node.inputs[3].name = 'input2';
  node.inputs[4].name = 'input3';
  assert.deepEqual(page.bars(node), [[3, 'input2', 'solid']]);
  assert.deepEqual(page.rows(), [['5-in-3', 'solid']]);
});

test('a collapsed switch shows no bar', async () => {
  const page = await load();
  const node = page.add('ImpactSwitch', 5, SLOTS, 2, { collapsed: true });
  assert.deepEqual(page.bars(node), []);
  assert.deepEqual(page.rows(), []);
});

test('zoomed out, where the canvas draws no labels, the canvas draws no bar', async () => {
  const page = await load();
  const node = page.add('ImpactSwitch', 5, SLOTS, 2);
  page.canvas.low_quality = true;
  assert.deepEqual(page.bars(node), []);
  assert.deepEqual(page.rows(), [['5-in-3', 'solid']]);
});

test('the legacy switches get the bar too, other nodes with numbered inputs do not', async () => {
  const page = await load();
  const latent = page.add('LatentSwitch', 6, ['select', 'sel_mode', 'input1', 'input2', 'input3'], 1);
  const segs = page.add('SEGSSwitch', 7, ['select', 'sel_mode', 'input1', 'input2', 'input3'], 2);
  const list = page.add('ImpactMakeAnyList', 8, ['input1', 'input2'], 1);
  assert.deepEqual([page.bars(latent), page.bars(segs), page.bars(list)], [[[2, 'input1', 'solid']], [[3, 'input2', 'solid']], []]);
  assert.deepEqual(page.rows(), [['6-in-2', 'solid'], ['7-in-3', 'solid']]);
});

test('select has a link and the switch has not run: no bar', async () => {
  const page = await load();
  const node = page.add('ImpactSwitch', 5, SLOTS, 2, { linked: ['select', ...LINKED] });
  assert.deepEqual(page.bars(node), []);
  assert.deepEqual(page.rows(), []);
});

test('the switch tells which input it took: a weak bar there, never a solid one', async () => {
  const page = await load();
  const node = page.add('ImpactSwitch', 5, SLOTS, 1, { linked: ['select', ...LINKED] });
  page.send('impact-switch-select', { workflow: 'open-tab', node_id: '5', select: 3 });
  assert.deepEqual(page.bars(node), [[4, 'input3', 'weak']]);
  assert.deepEqual(page.rows(), [['5-in-4', 'weak']]);
});

test('the run took a number with no input of that name: no bar, and drawing does not fail', async () => {
  const page = await load();
  const node = page.add('ImpactSwitch', 5, SLOTS, 1, { linked: ['select', ...LINKED] });
  page.send('impact-switch-select', { workflow: 'open-tab', node_id: '5', select: 7 });
  assert.deepEqual(page.bars(node), []);
  assert.deepEqual(page.rows(), []);
});

test('a run of another workflow tab reports a switch with the same id: the switch of the open tab gets no bar', async () => {
  const page = await load();
  const node = page.add('ImpactSwitch', 5, SLOTS, 1, { linked: ['select', ...LINKED] });
  page.send('impact-switch-select', { workflow: 'other-tab', node_id: '5', select: 2 });
  assert.deepEqual(page.bars(node), []);
  assert.deepEqual(page.rows(), []);
});

test('two switches on one Int: each gets the bar of what it took', async () => {
  const page = await load();
  const first = page.add('ImpactSwitch', 5, SLOTS, 1, { linked: ['select', ...LINKED] });
  const second = page.add('ImpactSwitch', 6, SLOTS, 1, { linked: ['select', ...LINKED] });
  page.send('impact-switch-select', { workflow: 'open-tab', node_id: '5', select: 2 });
  page.send('impact-switch-select', { workflow: 'open-tab', node_id: '6', select: 3 });
  assert.deepEqual([page.bars(first), page.bars(second)], [[[3, 'input2', 'weak']], [[4, 'input3', 'weak']]]);
});

test('a new run hides the bar until the switch tells again, then shows the new choice', async () => {
  const page = await load();
  const node = page.add('ImpactSwitch', 5, SLOTS, 1, { linked: ['select', ...LINKED] });
  page.send('impact-switch-select', { workflow: 'open-tab', node_id: '5', select: 3 });
  page.send('execution_start', {});
  assert.deepEqual(page.bars(node), []);
  assert.deepEqual(page.rows(), []);
  page.send('impact-switch-select', { workflow: 'open-tab', node_id: '5', select: 2 });
  assert.deepEqual(page.bars(node), [[3, 'input2', 'weak']]);
});

test('the next run takes the switch from the cache: the bar stays', async () => {
  const page = await load();
  const node = page.add('ImpactSwitch', 5, SLOTS, 1, { linked: ['select', ...LINKED] });
  page.send('impact-switch-select', { workflow: 'open-tab', node_id: '5', select: 3 });
  page.send('execution_start', {});
  page.send('execution_cached', { nodes: ['1', '5'] });
  page.send('execution_success', {});
  assert.deepEqual(page.bars(node), [[4, 'input3', 'weak']]);
});

test('a run in which the switch neither ran nor came from the cache drops its bar', async () => {
  const page = await load();
  const node = page.add('ImpactSwitch', 5, SLOTS, 1, { linked: ['select', ...LINKED] });
  page.send('impact-switch-select', { workflow: 'open-tab', node_id: '5', select: 3 });
  page.send('execution_start', {});
  page.send('execution_cached', { nodes: ['1'] });
  page.send('execution_error', {});
  page.send('execution_cached', { nodes: ['5'] });
  assert.deepEqual(page.bars(node), []);
});

test('the link on select changes: the bar of the run goes', async () => {
  const page = await load();
  const node = page.add('ImpactSwitch', 5, SLOTS, 1, { linked: ['select', ...LINKED] });
  page.send('impact-switch-select', { workflow: 'open-tab', node_id: '5', select: 3 });
  node.inputs[1].link = 99;
  assert.deepEqual(page.bars(node), []);
  assert.deepEqual(page.rows(), []);
});

test('the link on select is removed: the solid bar of the widget comes back', async () => {
  const page = await load();
  const node = page.add('ImpactSwitch', 5, SLOTS, 1, { linked: ['select', ...LINKED] });
  page.send('impact-switch-select', { workflow: 'open-tab', node_id: '5', select: 3 });
  node.inputs[1].link = null;
  assert.deepEqual(page.bars(node), [[0, 'input1', 'solid']]);
  assert.deepEqual(page.rows(), [['5-in-0', 'solid']]);
});

test('the input the run took is linked to something else since: the bar of the run goes', async () => {
  const page = await load();
  const node = page.add('ImpactSwitch', 5, SLOTS, 1, { linked: ['select', ...LINKED] });
  page.send('impact-switch-select', { workflow: 'open-tab', node_id: '5', select: 3 });
  node.inputs[4].link = 77;
  assert.deepEqual(page.bars(node), []);
});

test('drawing the bar leaves the node as it was', async () => {
  const page = await load();
  const node = page.add('ImpactSwitch', 5, SLOTS, 2, { labels: { input2: 'mine' } });
  const before = JSON.stringify(node);
  page.bars(node);
  page.rows();
  assert.equal(JSON.stringify(node), before);
});

const INVERSED = ['input', 'select', 'sel_mode'];
const OUTPUTS = ['output1', 'output2', 'output3', 'output4'];
const inversed = (page, select, { linked = ['input', 'output1', 'output2', 'output3'], ...options } = {}) =>
  page.add('ImpactInversedSwitch', 5, INVERSED, select, { outputs: OUTPUTS, linked, ...options });

test('Inversed Switch: select names an output: its row is tinted and starts with a solid bar, on the canvas and in Nodes 2.0', async () => {
  const page = await load();
  const node = inversed(page, 2);
  assert.deepEqual(page.bars(node), [[1, 'output2', 'solid']]);
  assert.deepEqual(page.rows(), [['5-out-1', 'solid']]);
  node.widgets[0].value = 4;
  assert.deepEqual(page.bars(node), [[3, 'output4', 'solid']]);
  assert.deepEqual(page.rows(), [['5-out-3', 'solid']]);
});

test('Inversed Switch: the bar stands 6 px before the longest output label, also a hand label with emoji, whichever output is selected', async () => {
  const page = await load();
  const node = inversed(page, 1, { labels: { output1: '1️⃣ ENABLE ✅ the long one', output3: '3️⃣ DISABLE ❌' } });
  assert.deepEqual(page.bars(node), [[0, '1️⃣ ENABLE ✅ the long one', 'solid']]);
  node.widgets[0].value = 2;
  assert.deepEqual(page.bars(node), [[1, 'output2', 'solid']]);
});

test('Inversed Switch at its narrowest: on a row whose input label reaches into the column, the bar stops 6 px after that label', async () => {
  const page = await load();
  const node = inversed(page, 1, { labels: { input: 'longer input' } });
  node.size[0] = 160;
  assert.deepEqual(page.bars(node), [[0, 'output1', 'solid']]);
  node.widgets[0].value = 2;
  assert.deepEqual(page.bars(node), [[1, 'output2', 'solid']]);
});

test('Inversed Switch: select is beyond the outputs: no bar', async () => {
  const page = await load();
  const node = inversed(page, 5);
  assert.deepEqual([page.bars(node), page.rows()], [[], []]);
  node.widgets[0].value = 3;
  assert.deepEqual([page.bars(node), page.rows()], [[[2, 'output3', 'solid']], [['5-out-2', 'solid']]]);
});

test('Inversed Switch: collapsed shows no bar, zoomed out only the canvas shows none', async () => {
  const page = await load();
  const node = inversed(page, 2, { collapsed: true });
  assert.deepEqual([page.bars(node), page.rows()], [[], []]);
  node.collapsed = false;
  page.canvas.low_quality = true;
  assert.deepEqual([page.bars(node), page.rows()], [[], [['5-out-1', 'solid']]]);
});

test('Inversed Switch: select has a link: no bar before a run, a weak bar on the output the run sent to after it', async () => {
  const page = await load();
  const node = inversed(page, 1, { linked: ['input', 'select', 'output1', 'output2', 'output3'] });
  assert.deepEqual([page.bars(node), page.rows()], [[], []]);
  page.send('impact-switch-select', { workflow: 'open-tab', node_id: '5', select: 3 });
  assert.deepEqual(page.bars(node), [[2, 'output3', 'weak']]);
  assert.deepEqual(page.rows(), [['5-out-2', 'weak']]);
});

test('Inversed Switch: a run of another workflow tab, or one that sent to an output the node does not have, marks nothing', async () => {
  const page = await load();
  const node = inversed(page, 1, { linked: ['input', 'select', 'output1', 'output2', 'output3'] });
  page.send('impact-switch-select', { workflow: 'other-tab', node_id: '5', select: 2 });
  assert.deepEqual([page.bars(node), page.rows()], [[], []]);
  page.send('impact-switch-select', { workflow: 'open-tab', node_id: '5', select: 7 });
  assert.deepEqual([page.bars(node), page.rows()], [[], []]);
  page.send('impact-switch-select', { workflow: 'open-tab', node_id: '5', select: 2 });
  assert.deepEqual(page.bars(node), [[1, 'output2', 'weak']]);
});

test('Inversed Switch: the links of the output the run sent to change: the bar of the run goes', async () => {
  for (const change of [
    output => output[1].links.push(77),
    output => { output[1].links = []; },
    output => { output.splice(1, 1); output.forEach((slot, index) => { slot.name = `output${index + 1}`; }); },
  ]) {
    const page = await load();
    const node = inversed(page, 1, { linked: ['input', 'select', 'output1', 'output2', 'output3'] });
    page.send('impact-switch-select', { workflow: 'open-tab', node_id: '5', select: 2 });
    assert.deepEqual(page.bars(node), [[1, 'output2', 'weak']]);
    change(node.outputs);
    assert.deepEqual([page.bars(node), page.rows()], [[], []], String(change));
  }
});

test('Inversed Switch: the link on select changes, the bar of the run goes; it is removed, the solid bar of the widget comes back', async () => {
  const page = await load();
  const node = inversed(page, 1, { linked: ['input', 'select', 'output1', 'output2', 'output3'] });
  page.send('impact-switch-select', { workflow: 'open-tab', node_id: '5', select: 3 });
  assert.deepEqual(page.bars(node), [[2, 'output3', 'weak']]);
  node.inputs[1].link = 99;
  assert.deepEqual([page.bars(node), page.rows()], [[], []]);
  node.inputs[1].link = null;
  assert.deepEqual(page.bars(node), [[0, 'output1', 'solid']]);
  assert.deepEqual(page.rows(), [['5-out-0', 'solid']]);
  const before = JSON.stringify(node);
  page.bars(node);
  page.rows();
  assert.equal(JSON.stringify(node), before);
});
