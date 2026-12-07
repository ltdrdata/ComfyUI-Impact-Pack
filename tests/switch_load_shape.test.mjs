import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const source = readFileSync(new URL('../js/impact-pack.js', import.meta.url), 'utf8');
const SOURCES = { 1: 'first', 2: 'second', 3: 'third', 4: 'fourth' };
const UNSET = 999999;

// A switch as a workflow saved it: `saved` holds the source node of each input, or null for an empty one.
async function loadSwitch(name, saved, select, { nameInputs = false, labels = {} } = {}) {
  const extensions = [];
  const frames = [];
  const graph = { links: {}, getNodeById: id => ({ id, title: SOURCES[id] }) };
  const app = {
    graph,
    registerExtension: extension => extensions.push(extension),
    extensionManager: { setting: { get: id => id === 'Impact.Switch.NameInputs' && nameInputs } },
  };
  const context = vm.createContext({ window: {}, console, requestAnimationFrame: frame => frames.push(frame) });
  const imports = {
    '../../scripts/app.js': { app, ComfyApp: {} },
    '../../scripts/api.js': { api: { addEventListener() {}, fetchApi: async () => ({ json: async () => ({ data: [] }) }) } },
    './common.js': { customAlert() {}, isBeforeFrontendVersion: () => false },
  };
  const module = new vm.SourceTextModule(source, { context });
  await module.link(specifier => new vm.SyntheticModule(Object.keys(imports[specifier]), function () {
    for (const [key, value] of Object.entries(imports[specifier])) this.setExport(key, value);
  }, { context }));
  await module.evaluate();

  // The parts of LiteGraph the switch uses; the frontend keeps the widget inputs after input1.
  class Node {
    getInputNode(slot) { return graph.getNodeById(graph.links[this.inputs[slot].link]?.origin_id); }
    removeInput(slot) { this.inputs.splice(slot, 1); }
    addInput(name, type) { this.inputs.push({ name, type, link: null }); }
  }
  await extensions.find(extension => extension.name === 'Comfy.Impack').beforeRegisterNodeDef(Node, { name }, app);
  const inputs = saved.map((source, i) => {
    const input = { name: `input${i + 1}`, type: '*', link: null };
    if (source) graph.links[input.link = 100 + i] = { origin_id: source };
    if (labels[input.name]) input.label = labels[input.name];
    return input;
  });
  inputs.splice(1, 0, { name: 'select', type: 'INT', link: null, widget: { name: 'select' } }, { name: 'sel_mode', type: 'BOOLEAN', link: null, widget: { name: 'sel_mode' } });
  const node = Object.assign(new Node(), {
    graph, inputs, outputs: [{ type: '*' }, { type: 'STRING' }, { type: 'INT' }],
    widgets: [{ name: 'select', value: select, options: { min: 1, max: UNSET } }, { name: 'sel_mode', value: false, options: {} }],
  });
  // A load as the frontend makes it: each link is connected while the graph is configured, then the node is told, then the frames it asked for run.
  const configure = () => {
    app.configuringGraph = true;
    node.inputs.forEach((input, slot) => input.link != null && node.onConnectionsChange(1, slot, true, graph.links[input.link]));
    app.configuringGraph = false;
    node.onAfterGraphConfigured();
    frames.splice(0).forEach(frame => frame());
  };
  return { node, configure };
}

// What the node shows: each input with the node linked to it, then select and its limit.
function shown(node) {
  const inputs = node.inputs.filter(input => input.name !== 'select' && input.name !== 'sel_mode')
    .map(input => [input.label ?? input.name, input.link == null ? null : SOURCES[node.graph.links[input.link].origin_id]]);
  return { inputs, select: node.widgets[0].value, max: node.widgets[0].options.max };
}

const empty = count => Array(count).fill(null);
const three = [1, 2, 3];
const linkedThree = [['input1', 'first'], ['input2', 'second'], ['input3', 'third'], ['input4', null]];

for (const name of ['ImpactSwitch', 'LatentSwitch', 'SEGSSwitch']) {
  for (const [what, saved, select] of [
    ['an empty input after the links, 16 inputs saved', [...three, ...empty(13)], 5],
    ['no such input, 16 inputs saved', [...three, ...empty(13)], 99],
    ['the empty last input, 4 inputs saved', [...three, null], 4],
    ['no such input, 4 inputs saved', [...three, null], 5],
    ['no such input far past the end, 4 inputs saved', [...three, null], 99],
  ]) {
    test(`${name}: a select of ${what} becomes the last linked input`, async () => {
      const { node, configure } = await loadSwitch(name, saved, select);
      configure();
      assert.deepEqual(shown(node), { inputs: linkedThree, select: 3, max: 3 });
    });
  }

  test(`${name}: a select of a linked input after an empty one keeps that input under its new number`, async () => {
    const { node, configure } = await loadSwitch(name, [1, null, 3, 4, ...empty(12)], 3);
    configure();
    assert.deepEqual(shown(node), { inputs: [['input1', 'first'], ['input2', 'third'], ['input3', 'fourth'], ['input4', null]], select: 2, max: 3 });
  });

  test(`${name}: a select of an empty input between links becomes the linked input before it`, async () => {
    const { node, configure } = await loadSwitch(name, [1, null, 3, ...empty(13)], 2);
    configure();
    assert.deepEqual(shown(node), { inputs: [['input1', 'first'], ['input2', 'third'], ['input3', null]], select: 1, max: 2 });
  });

  test(`${name}: a select of an empty input before every link becomes input1`, async () => {
    const { node, configure } = await loadSwitch(name, [null, 2, 3, null], 1);
    configure();
    assert.deepEqual(shown(node), { inputs: [['input1', 'second'], ['input2', 'third'], ['input3', null]], select: 1, max: 2 });
  });

  test(`${name}: a switch saved in the editor's shape loads as it was saved`, async () => {
    const { node, configure } = await loadSwitch(name, [...three, null], 2);
    configure();
    assert.deepEqual(shown(node), { inputs: linkedThree, select: 2, max: 3 });
  });

  test(`${name}: a switch saved without an empty input gets one`, async () => {
    const { node, configure } = await loadSwitch(name, three, 3);
    configure();
    assert.deepEqual(shown(node), { inputs: linkedThree, select: 3, max: 3 });
    assert.equal(node.inputs.at(-1).type, node.outputs[0].type);
  });

  test(`${name}: an unconnected switch keeps its select and one empty input`, async () => {
    const { node, configure } = await loadSwitch(name, empty(16), 3);
    configure();
    assert.deepEqual(shown(node), { inputs: [['input1', null]], select: 3, max: UNSET });
  });

  test(`${name}: loading the loaded switch again changes nothing`, async () => {
    const { node, configure } = await loadSwitch(name, [1, null, 3, 4, ...empty(12)], 3);
    configure();
    const once = shown(node);
    configure();
    assert.deepEqual(shown(node), once);
  });
}

test('ImpactSwitch: a label the setting wrote follows the new number, and a label typed by hand stays', async () => {
  const labels = { input1: '1 - first', input3: '3 - third', input4: 'mine' };
  const { node, configure } = await loadSwitch('ImpactSwitch', [1, null, 3, 4, ...empty(12)], 4, { nameInputs: true, labels });
  configure();
  assert.deepEqual(shown(node), { inputs: [['1 - first', 'first'], ['2 - third', 'third'], ['mine', 'fourth'], ['input4', null]], select: 3, max: 3 });
});
