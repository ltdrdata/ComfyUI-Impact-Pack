import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const source = readFileSync(new URL('../js/impact-pack.js', import.meta.url), 'utf8');
const SOURCES = { 1: 'first', 2: 'second', 3: 'third', 4: 'fourth' };
const UNSET = 999999;

async function extension(app, frames) {
  const extensions = [];
  app.registerExtension = registered => extensions.push(registered);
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
  return extensions.find(registered => registered.name === 'Comfy.Impack');
}

async function loadSwitch(name, saved, select, { nameInputs = false, labels = {} } = {}) {
  const frames = [];
  const graph = { links: {}, getNodeById: id => ({ id, title: SOURCES[id] }) };
  const app = {
    graph,
    extensionManager: { setting: { get: id => id === 'Impact.Switch.NameInputs' && nameInputs } },
  };
  const impact = await extension(app, frames);

  class Node {
    getInputNode(slot) { return graph.getNodeById(graph.links[this.inputs[slot].link]?.origin_id); }
    removeInput(slot) { this.inputs.splice(slot, 1); }
    addInput(name, type) { this.inputs.push({ name, type, link: null }); }
  }
  await impact.beforeRegisterNodeDef(Node, { name }, app);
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
  const configure = () => {
    app.configuringGraph = true;
    node.inputs.forEach((input, slot) => input.link != null && node.onConnectionsChange(1, slot, true, graph.links[input.link]));
    app.configuringGraph = false;
    node.onAfterGraphConfigured();
    frames.splice(0).forEach(frame => frame());
  };
  return { node, configure };
}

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

async function loadInversedSwitch(linked, count, select) {
  const frames = [];
  const titles = { 1: 'String' };
  const graph = {
    links: { 1: { origin_id: 1, origin_slot: 0, target_id: 10, target_slot: 0, type: 'STRING' } }, _nodes_by_id: {},
    getNodeById: id => ({ id, title: titles[id], outputs: [{ type: 'STRING' }], inputs: [{ type: '*' }] }),
  };
  const app = { graph, extensionManager: { setting: { get: () => false } } };
  const impact = await extension(app, frames);

  // As the frontend's removeOutput: the links of the outputs behind the removed one move up one slot.
  class Node {
    removeOutput(slot) {
      this.outputs.splice(slot, 1);
      for (const link of Object.values(graph.links)) if (link.origin_id === 10 && link.origin_slot > slot) link.origin_slot--;
    }
    addOutput(name, type) { this.outputs.push({ name, type, links: null }); }
  }
  await impact.beforeRegisterNodeDef(Node, { name: 'ImpactInversedSwitch' }, app);
  const outputs = Array.from({ length: count }, (_, i) => ({ name: `output${i + 1}`, type: '*', links: null }));
  for (const number of linked) {
    const id = 100 + number;
    titles[20 + number] = `saved on output${number}`;
    graph.links[id] = { origin_id: 10, origin_slot: number - 1, target_id: 20 + number, target_slot: 0, type: 'STRING' };
    outputs[number - 1].links = [id];
  }
  const node = Object.assign(new Node(), {
    id: 10, graph, outputs,
    inputs: [{ name: 'input', type: '*', link: 1 }, { name: 'select', type: 'INT', link: null, widget: { name: 'select' } }, { name: 'sel_mode', type: 'BOOLEAN', link: null, widget: { name: 'sel_mode' } }],
    widgets: [{ name: 'select', value: 1, options: { min: 1, max: UNSET } }, { name: 'sel_mode', value: false, options: {} }],
  });
  // As the frontend's configure: the links are connected before the saved widget values are restored.
  const configure = () => {
    app.configuringGraph = true;
    node.inputs.forEach((input, slot) => input.link != null && node.onConnectionsChange(1, slot, true, graph.links[input.link]));
    node.outputs.forEach((output, slot) => output.links?.forEach(id => node.onConnectionsChange(2, slot, true, graph.links[id])));
    node.widgets[0].value = select;
    app.configuringGraph = false;
    node.onAfterGraphConfigured?.();
    frames.splice(0).forEach(frame => frame());
    select = node.widgets[0].value;
  };
  return { node, configure };
}

function shownOutputs(node) {
  const title = id => node.graph.getNodeById(node.graph.links[id].target_id).title;
  const outputs = node.outputs.map(output => [output.name, (output.links ?? []).map(title)]);
  const gets = Object.keys(node.graph.links).filter(id => node.graph.links[id].origin_id === 10 && node.graph.links[id].origin_slot === node.widgets[0].value - 1).map(title);
  return { outputs, select: node.widgets[0].value, max: node.widgets[0].options.max, gets };
}

const sentThree = [['output1', ['saved on output1']], ['output2', ['saved on output2']], ['output3', ['saved on output3']], ['output4', []]];

for (const [what, count, select] of [
  ['an empty output after the links, 16 outputs saved', 16, 5],
  ['no such output, 16 outputs saved', 16, 99],
  ['the empty last output, 4 outputs saved', 4, 4],
  ['no such output, 4 outputs saved', 4, 5],
  ['no such output far past the end, 4 outputs saved', 4, 99],
]) {
  test(`ImpactInversedSwitch: a select of ${what} becomes the last linked output`, async () => {
    const { node, configure } = await loadInversedSwitch([1, 2, 3], count, select);
    configure();
    assert.deepEqual(shownOutputs(node), { outputs: sentThree, select: 3, max: 3, gets: ['saved on output3'] });
  });
}

test('ImpactInversedSwitch: a select of a linked output after an empty one keeps sending to the same node', async () => {
  const { node, configure } = await loadInversedSwitch([1, 3, 4], 16, 3);
  configure();
  assert.deepEqual(shownOutputs(node), {
    outputs: [['output1', ['saved on output1']], ['output2', ['saved on output3']], ['output3', ['saved on output4']], ['output4', []]],
    select: 2, max: 3, gets: ['saved on output3'],
  });
});

test('ImpactInversedSwitch: a select of an empty output between links becomes the linked output before it', async () => {
  const { node, configure } = await loadInversedSwitch([1, 3], 16, 2);
  configure();
  assert.deepEqual(shownOutputs(node), {
    outputs: [['output1', ['saved on output1']], ['output2', ['saved on output3']], ['output3', []]], select: 1, max: 2, gets: ['saved on output1'],
  });
});

test('ImpactInversedSwitch: a select of an empty output before every link becomes output1', async () => {
  const { node, configure } = await loadInversedSwitch([2, 3], 4, 1);
  configure();
  assert.deepEqual(shownOutputs(node), {
    outputs: [['output1', ['saved on output2']], ['output2', ['saved on output3']], ['output3', []]], select: 1, max: 2, gets: ['saved on output2'],
  });
});

test("ImpactInversedSwitch: a switch saved in the editor's shape loads as it was saved", async () => {
  const { node, configure } = await loadInversedSwitch([1, 2, 3], 4, 2);
  configure();
  assert.deepEqual(shownOutputs(node), { outputs: sentThree, select: 2, max: 3, gets: ['saved on output2'] });
});

test('ImpactInversedSwitch: a switch saved without an empty output gets one', async () => {
  const { node, configure } = await loadInversedSwitch([1, 2, 3], 3, 3);
  configure();
  assert.deepEqual(shownOutputs(node), { outputs: sentThree, select: 3, max: 3, gets: ['saved on output3'] });
  assert.equal(node.outputs.at(-1).type, node.outputs[0].type);
});

test('ImpactInversedSwitch: a switch with no linked output keeps its select and one empty output', async () => {
  const { node, configure } = await loadInversedSwitch([], 16, 3);
  configure();
  assert.deepEqual(shownOutputs(node), { outputs: [['output1', []]], select: 3, max: UNSET, gets: [] });
});

test('ImpactInversedSwitch: loading the loaded switch again changes nothing', async () => {
  const { node, configure } = await loadInversedSwitch([1, 3, 4], 16, 3);
  configure();
  const once = shownOutputs(node);
  configure();
  assert.deepEqual(shownOutputs(node), once);
});
