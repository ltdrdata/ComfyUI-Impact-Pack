import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const source = readFileSync(new URL('../js/switch-select-range.js', import.meta.url), 'utf8');
const sides = readFileSync(new URL('../js/switch-selected.js', import.meta.url), 'utf8');
const UNLINKED = { min: 0, max: 9223372036854775807 };
const OUTPUT = 2;

async function evaluate(code, context, imports) {
  const module = new vm.SourceTextModule(code, { context });
  await module.link(specifier => new vm.SyntheticModule(Object.keys(imports[specifier]), function () {
    for (const [key, value] of Object.entries(imports[specifier])) this.setExport(key, value);
  }, { context }));
  await module.evaluate();
  return module.namespace;
}

async function load({ handlerBefore } = {}) {
  let extension;
  const frames = [];
  const graph = { nodes: [], links: {}, getLink(id) { return this.links[id]; }, getNodeById(id) { return this.nodes.find(node => node.id === id); } };
  const app = { canvas: { graph }, registerExtension: registered => { extension = registered; } };
  await evaluate(source, vm.createContext({ requestAnimationFrame: frame => frames.push(frame) }), {
    '../../scripts/app.js': { app },
    './switch-selected.js': await evaluate(sides, vm.createContext({ document: { createElement: () => ({}), head: { append() {} } } }), {
      '../../scripts/app.js': { app: { registerExtension() {} } },
      '../../scripts/api.js': { api: { addEventListener() {} } },
      './switch-none.js': { nodeOf() {} },
    }),
  });
  class Int {}
  if (handlerBefore) Int.prototype.onConnectionsChange = handlerBefore;
  class Switch {}
  extension.beforeRegisterNodeDef(Switch, { name: 'ImpactSwitch', input: { required: { select: ['INT', { min: 1, max: 999999 }] } } });
  extension.beforeRegisterNodeDef(Int, { name: 'ImpactInt', input: { required: { value: ['INT', { default: 0, ...UNLINKED, step: 1 }] } } });
  extension.setup();

  let nextLink = 1;
  const add = node => { graph.nodes.push(Object.assign(node, { graph })); return node; };
  const nextFrame = () => frames.splice(0).forEach(frame => frame());
  const int = (id, value, { shown = true } = {}) => {
    const node = add(Object.assign(new Int(), { id, type: 'ImpactInt', outputs: [{ links: [] }], widgets: [{ name: 'value', value, options: { ...UNLINKED, step: 1 } }] }));
    if (shown) nextFrame();
    return node;
  };
  const switchNode = (id, max, type = 'ImpactSwitch') => add(Object.assign(new Switch(), { id, type, widgets: [{ name: 'select', value: 1, options: { min: 1, max } }, { name: 'sel_mode', options: {} }],
    inputs: [{ name: 'input1' }, { name: 'select' }, { name: 'sel_mode' }], outputs: [] }));
  const other = id => add({ id, type: 'PreviewAny', inputs: [{ name: 'select' }], widgets: [{ name: 'select', options: { min: 1, max: 2 } }] });
  const link = (origin, target, name = 'select') => {
    const slot = target.inputs.findIndex(input => input.name === name);
    graph.links[nextLink] = { target_id: target.id, target_slot: slot };
    origin.outputs[0].links.push(target.inputs[slot].link = nextLink);
    origin.onConnectionsChange(OUTPUT, 0, true, graph.links[nextLink]);
    return nextLink++;
  };
  const unlink = (origin, id) => {
    origin.outputs[0].links = origin.outputs[0].links.filter(linked => linked !== id);
    delete graph.links[id];
    origin.onConnectionsChange(OUTPUT, 0, false);
  };
  const state = node => [node.widgets[0].value, node.widgets[0].options.min, node.widgets[0].options.max];
  return { app, graph, Switch, frames, int, switchNode, other, link, unlink, state, nextFrame };
}

test('an ImpactInt linked to the select of a switch takes the range of that select, and its value moves into it at once', async () => {
  const { int, switchNode, link, state } = await load();
  const [fresh, large] = [int(1, 0), int(2, 9)];
  assert.deepEqual(state(fresh), [0, UNLINKED.min, UNLINKED.max]);
  link(fresh, switchNode(10, 3));
  link(large, switchNode(11, 3));
  assert.deepEqual([state(fresh), state(large)], [[1, 1, 3], [3, 1, 3]]);
  assert.equal(fresh.widgets[0].options.step, 1);
});

test('each kind of switch, and the smallest range of several', async () => {
  const { int, switchNode, link, state } = await load();
  for (const [id, type] of ['ImpactSwitch', 'LatentSwitch', 'SEGSSwitch', 'ImpactInversedSwitch'].entries()) {
    const node = int(id + 1, 7);
    link(node, switchNode(id + 10, 4, type));
    assert.deepEqual(state(node), [4, 1, 4], type);
  }
  const node = int(5, 7);
  link(node, switchNode(20, 5));
  link(node, switchNode(21, 2, 'ImpactInversedSwitch'));
  link(node, switchNode(22, 3));
  assert.deepEqual(state(node), [2, 1, 2]);
});

test('a link to another node does not widen the range', async () => {
  const { int, switchNode, other, link, state, nextFrame } = await load();
  const node = int(1, 0);
  link(node, other(30));
  assert.deepEqual(state(node), [0, UNLINKED.min, UNLINKED.max]);
  link(node, switchNode(10, 3));
  link(node, other(31));
  nextFrame();
  assert.deepEqual(state(node), [1, 1, 3]);
});

test('only the select of a switch counts', async () => {
  const { int, switchNode, other, link, state, nextFrame } = await load();
  const node = int(1, 9);
  link(node, switchNode(10, 3), 'input1');
  link(node, other(30));
  nextFrame();
  assert.deepEqual(state(node), [9, UNLINKED.min, UNLINKED.max]);
});

test('without one of its switches the range is the smallest of the rest, and without any it is that of the node again', async () => {
  const { int, switchNode, link, unlink, state, nextFrame } = await load();
  const node = int(1, 9);
  const small = link(node, switchNode(10, 2));
  const large = link(node, switchNode(11, 4));
  assert.deepEqual(state(node), [2, 1, 2]);
  unlink(node, small);
  nextFrame();
  assert.deepEqual(state(node), [2, 1, 4]);
  unlink(node, large);
  nextFrame();
  assert.deepEqual(state(node), [2, UNLINKED.min, UNLINKED.max]);
});

test('the range follows the switch as it gets and loses inputs, and the value follows the range', async () => {
  const { int, switchNode, link, state, nextFrame } = await load();
  const [node, unlinked] = [int(1, 3), int(2, 9)];
  const sw = switchNode(10, 3);
  link(node, sw);
  for (const [max, expected] of [[4, [3, 1, 4]], [2, [2, 1, 2]], [0, [1, 1, 1]], [5, [1, 1, 5]]]) {
    sw.widgets[0].options.max = max;
    nextFrame();
    assert.deepEqual(state(node), expected);
  }
  assert.deepEqual(state(unlinked), [9, UNLINKED.min, UNLINKED.max]);
});

test('a deleted switch, which leaves its link at the node, gives the range back', async () => {
  const { graph, int, switchNode, link, state, nextFrame } = await load();
  const node = int(1, 0);
  link(node, switchNode(10, 3));
  graph.nodes.pop();
  assert.deepEqual(node.outputs[0].links, [1]);
  nextFrame();
  assert.deepEqual(state(node), [1, UNLINKED.min, UNLINKED.max]);
});

test('a graph that was just loaded or pasted keeps its values, though its range changes while it loads', async () => {
  const { int, switchNode, other, link, state, nextFrame } = await load();
  const node = int(1, 5, { shown: false });
  const sw = switchNode(10, 6);
  link(node, sw);
  assert.deepEqual(state(node), [5, 1, 6]);
  sw.widgets[0].options.max = 3;
  nextFrame();
  nextFrame();
  link(node, other(30));
  assert.deepEqual(state(node), [5, 1, 3]);
  sw.widgets[0].options.max = 4;
  nextFrame();
  assert.deepEqual(state(node), [4, 1, 4]);
});

test('only the nodes of the open graph, on every frame', async () => {
  const { app, frames, int, switchNode, link, state, nextFrame } = await load();
  const node = int(1, 0);
  const sw = switchNode(10, 3);
  link(node, sw);
  app.canvas.graph = { nodes: [] };
  sw.widgets[0].options.max = 2;
  nextFrame();
  assert.deepEqual(state(node), [1, 1, 3]);
  assert.equal(frames.length, 1);
});

test('the range comes in another options object, and only when it changes', async () => {
  const { int, switchNode, link, nextFrame } = await load();
  const node = int(1, 0);
  const unlinked = node.widgets[0].options;
  nextFrame();
  assert.equal(node.widgets[0].options, unlinked);
  link(node, switchNode(10, 3));
  const linked = node.widgets[0].options;
  assert.notEqual(linked, unlinked);
  assert.deepEqual({ ...linked }, { min: 1, max: 3, step: 1 });
  nextFrame();
  assert.equal(node.widgets[0].options, linked);
});

test('the handler the type had before is still called, with its arguments', async () => {
  const calls = [];
  const { Switch, int } = await load({ handlerBefore(...args) { calls.push([this, ...args]); } });
  const node = int(1, 4);
  node.onConnectionsChange(1, 0, true, 'link');
  assert.deepEqual(calls, [[node, 1, 0, true, 'link']]);
  assert.deepEqual([node.widgets[0].value, Object.hasOwn(Switch.prototype, 'onConnectionsChange')], [4, false]);
});
