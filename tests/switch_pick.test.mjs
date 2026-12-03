import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const source = readFileSync(new URL('../js/switch-pick.js', import.meta.url), 'utf8');
const sides = readFileSync(new URL('../js/switch-selected.js', import.meta.url), 'utf8');
const COMMAND = 'impact-select-in-switches';

async function evaluate(code, context, imports) {
  const module = new vm.SourceTextModule(code, { context });
  await module.link(specifier => new vm.SyntheticModule(Object.keys(imports[specifier]), function () {
    for (const [key, value] of Object.entries(imports[specifier])) this.setExport(key, value);
  }, { context }));
  await module.evaluate();
  return module.namespace;
}

async function load() {
  const changes = [];
  const menus = [];
  let extension;
  const graph = { nodes: {}, links: {}, getLink(id) { return this.links[id]; }, getNodeById(id) { return this.nodes[id]; } };
  const canvas = { selected_nodes: {}, setDirty() {},
    emitBeforeChange: () => changes.push('before'),
    emitAfterChange: () => changes.push(Object.values(graph.nodes).filter(node => node.widgets).map(node => node.widgets[0].value).join()) };
  const page = { head: [] };
  const context = vm.createContext({
    LiteGraph: { ContextMenu: class { constructor(rows, options) { menus.push({ rows, options }); } } },
    document: { createElement: tag => ({ tag }), head: { append: element => page.head.push(element) }, addEventListener(name, listener) { page[name] = listener; } },
  });
  await evaluate(source, context, {
    '../../scripts/app.js': { app: { canvas, registerExtension: registered => { extension = registered; registered.setup(); } } },
    './switch-selected.js': await evaluate(sides, vm.createContext({ document: { createElement: () => ({}), head: { append() {} } } }), {
      '../../scripts/app.js': { app: { registerExtension() {} } },
      '../../scripts/api.js': { api: { addEventListener() {} } },
      './switch-none.js': { nodeOf() {} },
    }),
  });

  let nextLink = 1;
  const add = node => graph.nodes[node.id] = Object.assign(node, { graph, pos: [node.id * 10, node.id * 20] });
  const switchNode = (id, title, select, { type = 'ImpactSwitch', selectLink = null } = {}) =>
    add({ id, title, type, inputs: [{ name: 'select', link: selectLink }, { name: 'sel_mode' }], widgets: [{ name: 'select', value: select }] });
  const sourceNode = (id, ...targets) => add({ id, title: `source ${id}`, type: 'Source', outputs: [{ links: targets.map(([target, name]) => {
    const input = target.inputs.find(slot => slot.name === name) ?? target.inputs[target.inputs.push({ name }) - 1];
    graph.links[input.link = nextLink] = { target_id: target.id, target_slot: target.inputs.indexOf(input) };
    return nextLink++;
  }) }] });
  const inversedSwitch = (id, title, select, { selectLink = null } = {}) => add({ id, title, type: 'ImpactInversedSwitch', widgets: [{ name: 'select', value: select }],
    inputs: [{ name: 'input' }, { name: 'select', link: selectLink }, { name: 'sel_mode' }], outputs: ['output1', 'output2', 'output3', 'output4'].map(name => ({ name, links: [] })) });
  const feed = (node, ...origins) => Object.assign(node, { inputs: origins.map(([sw, name]) => {
    const slot = sw.outputs.findIndex(output => output.name === name);
    graph.links[nextLink] = { origin_id: sw.id, origin_slot: slot };
    sw.outputs[slot].links.push(nextLink);
    return { name: `from ${name}`, link: nextLink++ };
  }) });
  const [command] = extension.commands;
  const inToolbox = item => Array.from(extension.getSelectionToolboxCommands(item));
  const runFor = (...nodes) => { canvas.selected_nodes = Object.fromEntries(nodes.map(node => [node.id, node])); command.function(); };
  const lastMenu = () => { const { rows, options } = menus.at(-1); return { rows: Array.from(rows, row => row && [row.content, row.disabled]), options, choose: index => options.callback(rows[index]) }; };
  return { page, graph, changes, menus, command, add, switchNode, sourceNode, inversedSwitch, feed, inToolbox, runFor, lastMenu };
}

test('a node linked to one switch has the command in the toolbox, and the command selects it there', async () => {
  const { page, changes, menus, command, switchNode, sourceNode, inToolbox, runFor } = await load();
  assert.equal(command.id, COMMAND);
  assert.match(page.head[0].textContent, new RegExp(`\\.${command.icon} \\{[^}]*mask: url`));
  const sw = switchNode(10, 'Switch (Any)', 1);
  sourceNode(1, [sw, 'input1']);
  const third = sourceNode(3, [sw, 'input3']);
  assert.deepEqual(inToolbox(third), [COMMAND]);
  assert.equal(sw.widgets[0].value, 1);
  runFor(third);
  assert.equal(sw.widgets[0].value, 3);
  assert.deepEqual(changes, ['before', '3']);
  assert.equal(menus.length, 0);
});

test('the latent and the SEGS switch', async () => {
  const { switchNode, sourceNode, inToolbox, runFor } = await load();
  const latent = switchNode(10, 'Switch (latent)', 1, { type: 'LatentSwitch' });
  const segs = switchNode(11, 'Switch (SEGS)', 1, { type: 'SEGSSwitch' });
  for (const sw of [latent, segs]) {
    const node = sourceNode(sw.id - 9, [sw, 'input2']);
    assert.deepEqual(inToolbox(node), [COMMAND]);
    runFor(node);
    assert.equal(sw.widgets[0].value, 2);
  }
});

test('no command without a switch input that it could select', async () => {
  const { graph, add, switchNode, sourceNode, inToolbox, runFor } = await load();
  const sw = switchNode(10, 'Switch (Any)', 1);
  const driven = switchNode(11, 'Switch (Any)', 1, { selectLink: 99 });
  const other = add({ id: 12, title: 'Preview', type: 'PreviewAny', inputs: [] });
  const group = { title: 'Group' };
  for (const item of [sourceNode(1, [other, 'source']), sourceNode(2, [switchNode(13, 'Switch (Any)', 1), 'select']), sourceNode(3, [driven, 'input2']), sourceNode(4), sw, group]) {
    assert.deepEqual(inToolbox(item), [], item.title);
  }
  const outside = sourceNode(5, [sw, 'input2']);
  graph.links[outside.outputs[0].links[0]] = { target_id: -20, target_slot: 0 };
  assert.deepEqual(inToolbox(outside), []);

  runFor(sourceNode(6, [driven, 'input3']), sw);
  assert.deepEqual([sw.widgets[0].value, driven.widgets[0].value], [1, 1]);
});

test('a node linked to several switches gets a menu at the last press, with a row for all of them and one for each', async () => {
  const { page, changes, switchNode, sourceNode, inToolbox, runFor, lastMenu } = await load();
  const switches = [switchNode(10, 'Switch (Any)', 1), switchNode(11, 'Switch (Any)', 2), switchNode(12, 'Model', 1), switchNode(13, 'VAE', 1)];
  const press = { clientX: 300, clientY: 200 };
  page.pointerdown({ clientX: 10, clientY: 10 });
  page.pointerdown(press);
  const selects = () => switches.map(sw => sw.widgets[0].value);
  const node = sourceNode(1, [switches[0], 'input2'], [switches[1], 'input2'], [switches[2], 'input3'], [switches[3], 'input4']);
  assert.deepEqual(inToolbox(node), [COMMAND]);
  runFor(node);
  assert.deepEqual(lastMenu().rows, [['All', false], null, ['Switch (Any) #10: input2', false], ['Switch (Any) #11: input2', true], ['Model: input3', false], ['VAE: input4', false]]);
  assert.equal(lastMenu().options.event, press);
  assert.deepEqual(selects(), [1, 2, 1, 1]);
  assert.deepEqual(changes, []);

  lastMenu().choose(4);
  assert.deepEqual(selects(), [1, 2, 3, 1]);
  runFor(node);
  assert.deepEqual(lastMenu().rows.slice(2).map(row => row[1]), [false, true, true, false]);
  lastMenu().choose(0);
  assert.deepEqual(selects(), [2, 2, 3, 4]);
  assert.deepEqual(changes, ['before', '1,2,3,1', 'before', '2,2,3,4']);
  runFor(node);
  assert.deepEqual(lastMenu().rows.filter(Boolean).map(row => row[1]), [true, true, true, true, true]);
});

test('several selected nodes get the rows of all of them', async () => {
  const { switchNode, sourceNode, runFor, lastMenu } = await load();
  const [model, vae] = [switchNode(10, 'Model', 1), switchNode(11, 'VAE', 1)];
  const [first, second] = [sourceNode(1, [model, 'input1']), sourceNode(2, [model, 'input2'], [vae, 'input2'])];
  runFor(first, second, sourceNode(3), model);
  assert.deepEqual(lastMenu().rows, [['All', false], null, ['Model: input1', true], ['Model: input2', false], ['VAE: input2', false]]);
  lastMenu().choose(4);
  assert.deepEqual([model.widgets[0].value, vae.widgets[0].value], [1, 2]);
});

test('a node fed by an output of an Inversed Switch has the command in the toolbox, and the command sends the input there', async () => {
  const { changes, menus, inversedSwitch, sourceNode, feed, inToolbox, runFor } = await load();
  const sw = inversedSwitch(10, 'Inversed Switch (Any)', 1);
  feed(sourceNode(1), [sw, 'output1']);
  const second = feed(sourceNode(2), [sw, 'output2']);
  assert.deepEqual(inToolbox(second), [COMMAND]);
  runFor(second);
  assert.equal(sw.widgets[0].value, 2);
  assert.deepEqual(changes, ['before', '2']);
  assert.equal(menus.length, 0);
});

test('a node between an Inversed Switch and a Switch gets a menu with a row for each, and All selects it in both in one step', async () => {
  const { changes, switchNode, inversedSwitch, sourceNode, feed, inToolbox, runFor, lastMenu } = await load();
  const inverse = inversedSwitch(10, 'Inversed Switch (Any)', 1);
  const sw = switchNode(11, 'Switch (Any)', 1);
  feed(sourceNode(1), [inverse, 'output1']);
  const between = feed(sourceNode(2, [sw, 'input3']), [inverse, 'output2']);
  assert.deepEqual(inToolbox(between), [COMMAND]);
  runFor(between);
  assert.deepEqual(lastMenu().rows, [['All', false], null, ['Inversed Switch (Any): output2', false], ['Switch (Any): input3', false]]);
  lastMenu().choose(0);
  assert.deepEqual([inverse.widgets[0].value, sw.widgets[0].value], [2, 3]);
  assert.deepEqual(changes, ['before', '2,3']);
  runFor(between);
  assert.deepEqual(lastMenu().rows.filter(Boolean).map(row => row[1]), [true, true, true]);
});

test('an Inversed Switch whose select is linked is no target', async () => {
  const { switchNode, inversedSwitch, sourceNode, feed, inToolbox, runFor } = await load();
  const inverse = inversedSwitch(10, 'Inversed Switch (Any)', 1, { selectLink: 99 });
  const sw = switchNode(11, 'Switch (Any)', 1);
  const fed = feed(sourceNode(1), [inverse, 'output2']);
  const between = feed(sourceNode(2, [sw, 'input3']), [inverse, 'output3']);
  assert.deepEqual(inToolbox(fed), []);
  runFor(between);
  assert.deepEqual([inverse.widgets[0].value, sw.widgets[0].value], [1, 3]);
  inverse.inputs[1].link = null;
  assert.deepEqual(inToolbox(fed), [COMMAND]);
  runFor(fed);
  assert.equal(inverse.widgets[0].value, 2);
});

test('a switch is a target only on the side it selects on: not for a node its output feeds, nor for the node that feeds an Inversed Switch', async () => {
  const { switchNode, inversedSwitch, sourceNode, feed, inToolbox, runFor } = await load();
  const sw = Object.assign(switchNode(10, 'Switch (Any)', 2), { outputs: [{ name: 'selected_value', links: [] }] });
  const inverse = inversedSwitch(11, 'Inversed Switch (Any)', 2);
  const fedBySwitch = feed(sourceNode(1), [sw, 'selected_value']);
  const feedsInverse = sourceNode(2, [inverse, 'input']);
  assert.deepEqual([inToolbox(fedBySwitch), inToolbox(feedsInverse)], [[], []]);
  runFor(fedBySwitch, feedsInverse);
  assert.deepEqual([sw.widgets[0].value, inverse.widgets[0].value], [2, 2]);
});
