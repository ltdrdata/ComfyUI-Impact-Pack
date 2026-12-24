import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const source = readFileSync(new URL('../js/impact-pack.js', import.meta.url), 'utf8');
const catalog = JSON.parse(readFileSync(new URL('./workflows/all-impact-nodes.widgets.json', import.meta.url)));

const COMBO = 'Select to add Wildcard';
const LABEL = 'Select Wildcard 🟢 Full Cache';
const PATHS = {
  '__mood__': 'mood.txt',
  '__place/town/harbor__': 'place/town/harbor.txt',
  '__camera/f1.8__': 'camera/f1.8.txt',
  '__notes/old.txt__': 'notes/old.txt.txt',
  '__a__b/__c____': 'a__b/__c__.txt',
  '__색/아름다운-색__': '색/아름다운-색.txt',
};
const WILDCARDS = Object.keys(PATHS);
const TYPES = catalog.nodes.filter(node => node.widgets.some(widget => widget.name === COMBO)).map(node => node.type);

// The widget class of the frontend keeps the value that Nodes 2.0 shows behind an accessor of its prototype.
// Nodes 2.0 draws a copy of the options, and copies them again when the widget gets another object for them.
class Widget {
  constructor({ name, value }) { Object.assign(this, { name, kept: value, inputEl: {}, options: { values: [] } }); }
  get value() { return this.kept; }
  set value(value) { this.kept = value; }
  get options() { return this.given; }
  set options(options) {
    if (options === this.given) return;
    this.given = options;
    this.draw();
  }
  draw() {
    this.drawn = { ...this.given };
    this.draws = (this.draws ?? 0) + 1;
  }
}

async function create(type, { vueNodesMode, folderLists = true, server = { data: WILDCARDS, on_demand_mode: false }, answer = Promise.resolve() }) {
  let extension;
  const listeners = {};
  const LiteGraph = { vueNodesMode };
  const context = vm.createContext({ window: {}, console, LiteGraph });
  const app = { extensionManager: { toast: { add() {} } }, registerExtension(value) { extension = value; } };
  const api = {
    addEventListener(event, listener) { (listeners[event] ??= []).push(listener); },
    fetchApi: async () => { await answer; return { json: async () => ({ ...server }) }; },
  };
  const imports = {
    '../../scripts/app.js': { app, ComfyApp: {} },
    '../../scripts/api.js': { api },
    './common.js': { customAlert() {}, isBeforeFrontendVersion: version => version === '1.61.3' && !folderLists },
  };
  const module = new vm.SourceTextModule(source, { context });
  await module.link(specifier => new vm.SyntheticModule(Object.keys(imports[specifier]), function () {
    for (const [key, value] of Object.entries(imports[specifier])) this.setExport(key, value);
  }, { context }));
  await module.evaluate();
  await new Promise(setImmediate);
  app.graph = { _nodes: [] };
  app.canvas = { setDirty() {} };

  const node = { comfyClass: type, isSubgraphNode: () => false, widgets: catalog.nodes.find(node => node.type === type).widgets.map(widget => new Widget(widget)) };
  app.graph._nodes.push({ subgraph: { _nodes: [node] } });
  extension.nodeCreated(node, app);
  const combo = node.widgets.find(widget => widget.name === COMBO);
  combo.kept = combo.value;  // adding a node to the graph copies the value of each widget, and calls onAdded after that
  node.onAdded?.({});
  node.widgets[0].value = '';
  combo.draw();
  return {
    LiteGraph, combo,
    listForOtherPacks: () => Array.from(module.namespace.get_wildcards_list()),
    drawn: () => ({ list: Array.from(combo.drawn.values), hint: combo.drawn.placeholder }),
    executed: () => Promise.all(listeners.executed.map(listener => listener({ detail: { node: '1', output: {} } }))),
    refreshCommand: () => extension.commands.find(command => command.id === 'refresh-impact-wildcard').function(),
    list: () => Array.from(combo.options.values),
    text: () => node.widgets[0].value,
    pick(value) {
      combo.kept = value;
      combo.value = value;
      return combo.callback(value, app.canvas, node);
    },
  };
}

for (const type of TYPES) {
  test(`${type}: Nodes 2.0 lists the wildcards as file paths, and a picked path adds the wildcard`, async () => {
    const { list, pick, text } = await create(type, { vueNodesMode: true });
    assert.deepEqual(list(), Object.values(PATHS));
    for (const path of list()) pick(path);
    assert.equal(text(), WILDCARDS.join(', '));
  });

  test(`${type}: the canvas lists the wildcards by name, and a picked name adds the wildcard`, async () => {
    const { list, pick, text } = await create(type, { vueNodesMode: false });
    assert.deepEqual(list(), WILDCARDS);
    for (const name of list()) pick(name);
    assert.equal(text(), WILDCARDS.join(', '));
  });
}

test('Nodes 2.0 of a frontend without folders in its lists keeps the names', async () => {
  const { list } = await create('ImpactWildcardEncode', { vueNodesMode: true, folderLists: false });
  assert.deepEqual(list(), WILDCARDS);
});

test('the list follows a change of the renderer while the node is open', async () => {
  const { LiteGraph, list, pick, text } = await create('ImpactWildcardEncode', { vueNodesMode: false });
  LiteGraph.vueNodesMode = true;
  assert.deepEqual(list(), Object.values(PATHS));
  pick('place/town/harbor.txt');
  LiteGraph.vueNodesMode = false;
  assert.deepEqual(list(), WILDCARDS);
  pick('__mood__');
  assert.equal(text(), '__place/town/harbor__, __mood__');
});

test('Nodes 2.0 shows the hint as a placeholder before a pick, after a pick and after a saved workflow sets the value, and the saved value stays the hint', async () => {
  const { combo, pick } = await create('ImpactWildcardEncode', { vueNodesMode: true });
  const state = () => ({ shown: combo.kept || { ...combo.options }.placeholder, picked: combo.kept !== '', saved: combo.value });
  assert.deepEqual(state(), { shown: LABEL, picked: false, saved: LABEL });
  pick('place/town/harbor.txt');
  assert.deepEqual(state(), { shown: LABEL, picked: false, saved: LABEL });
  combo.value = LABEL;
  assert.deepEqual(state(), { shown: LABEL, picked: false, saved: LABEL });
});

test('other packs get the names of the wildcards with Nodes 2.0 too', async () => {
  const { listForOtherPacks } = await create('ImpactWildcardEncode', { vueNodesMode: true });
  assert.deepEqual(listForOtherPacks(), WILDCARDS);
});

test('a node drawn before the server answers gets the list and the hint with the answer', async () => {
  let release;
  const answer = new Promise(resolve => { release = resolve; });
  const { drawn } = await create('ImpactWildcardEncode', { vueNodesMode: true, server: { data: ['__mood__'], on_demand_mode: true }, answer });
  assert.deepEqual(drawn().list, []);
  release();
  await new Promise(setImmediate);
  assert.deepEqual(drawn(), { list: ['mood.txt'], hint: 'Select Wildcard 🔵 On-Demand: 1 loaded' });
});

for (const [name, refresh] of Object.entries({
  'a run': node => node.executed(),
  'a pick': node => node.pick('mood.txt'),
  'the command Refresh Wildcard': node => node.refreshCommand(),
})) {
  test(`on demand, a drawn node shows the wildcards loaded since then after ${name}`, async () => {
    const server = { data: ['__mood__'], on_demand_mode: true };
    const node = await create('ImpactWildcardEncode', { vueNodesMode: true, server });
    assert.deepEqual(node.drawn(), { list: ['mood.txt'], hint: 'Select Wildcard 🔵 On-Demand: 1 loaded' });
    server.data = ['__mood__', '__place/town/harbor__'];
    await refresh(node);
    assert.deepEqual(node.drawn(), { list: ['mood.txt', 'place/town/harbor.txt'], hint: 'Select Wildcard 🔵 On-Demand: 2 loaded' });
    server.data = ['__mood__', '__place/town/harbor__', '__style/ink__'];
    await refresh(node);
    assert.deepEqual(node.drawn(), { list: ['mood.txt', 'place/town/harbor.txt', 'style/ink.txt'], hint: 'Select Wildcard 🔵 On-Demand: 3 loaded' });
  });
}

test('with the full cache, a drawn node shows the new list after the command Refresh Wildcard', async () => {
  const server = { data: ['__mood__', '__place/town/harbor__'], on_demand_mode: false };
  const { drawn, refreshCommand } = await create('ImpactWildcardEncode', { vueNodesMode: true, server });
  server.data = ['__mood__', '__style/ink__'];
  await refreshCommand();
  assert.deepEqual(drawn(), { list: ['mood.txt', 'style/ink.txt'], hint: LABEL });
});

test('on demand, a run that loads no wildcard does not draw a node again', async () => {
  const server = { data: ['__mood__'], on_demand_mode: true };
  const { combo, executed } = await create('ImpactWildcardEncode', { vueNodesMode: true, server });
  const draws = combo.draws;
  await Promise.all([executed(), executed()]);
  assert.equal(combo.draws, draws);
  server.data = ['__mood__', '__place/town/harbor__'];
  await Promise.all([executed(), executed()]);
  assert.equal(combo.draws, draws + 1);
});
