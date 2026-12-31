import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import v8 from 'node:v8';
import vm from 'node:vm';

const source = readFileSync(new URL('../js/switch-none.js', import.meta.url), 'utf8');
const titles = { 1: 'Load Checkpoint', 3: 'Branch', 4: 'Which checkpoint', 5: 'Switch (Any)', 6: 'Switch (Any)', 8: 'Negative' };

function prompt(select, input1 = ['1', 1]) {
  return {
    1: { class_type: 'CheckpointLoaderSimple', inputs: {} },
    3: { class_type: 'ImpactConditionalBranchSelMode', inputs: {} },
    4: { class_type: 'ImpactInt', inputs: { value: 3 } },
    5: { class_type: 'ImpactSwitch', inputs: { select, input1, input2: ['1', 1] } },
    6: { class_type: 'ImpactSwitch', inputs: { select: ['4', 0], input1: ['1', 1] } },
    8: { class_type: 'CLIPTextEncode', inputs: { clip: ['5', 0], text: 'blurry' } },
    9: { class_type: 'VAEDecode', inputs: { vae: ['1', 2] } },
  };
}

function element() {
  return {
    style: {}, children: [], listeners: {}, textContent: '',
    append(...added) { for (const child of added) { child.parent = this; this.children.push(child); } },
    remove() { this.parent.children = this.parent.children.filter(child => child !== this); },
    addEventListener(name, listener) { this.listeners[name] = listener; },
    getBoundingClientRect: () => ({ left: 0, top: 0, bottom: 0 }),
  };
}

function graphOfNodes() {
  const nodes = {};
  const graph = { getNodeById: id => nodes[id] ??= { id: String(id), title: titles[id], graph, strokeStyles: {}, setDirtyCanvas() {} } };
  return graph;
}

async function load(shown, { graph = graphOfNodes(), canvas, page } = {}) {
  const listeners = {};
  const area = element();
  const app = {
    rootGraph: graph,
    canvas: { graph, canvas: { parentElement: area }, ...canvas },
    canvasPosToClientPos: ([x, y]) => [(x + canvas.ds.offset[0]) * canvas.ds.scale + LAYER.left, (y + canvas.ds.offset[1]) * canvas.ds.scale + LAYER.top],
    graphToPrompt: async () => ({ output: structuredClone(shown) }),
    registerExtension: extension => extension.setup(),
  };
  const head = element();
  let nextFrame;
  const context = vm.createContext({ console, requestAnimationFrame(callback) { nextFrame = callback; }, document: { createElement: element, head, querySelector: element }, ...page });
  // The server: the prompts that run or have ended, by their id, as it ran them, each with the workflow it was queued from. `changes` is what the handler of a
  // pack does to a prompt on its way in. `asked` counts how often the page asked of a prompt, and `gave` is the graph it got. `hold` keeps the answer about a
  // prompt back until the test lets it go, and `fails` makes the request about a prompt fail, as when the connection is lost.
  const held = {};
  const failing = new Set();
  const server = {
    prompts: {}, changes: output => output, asked: {}, gave: {},
    fails(prompt_id) { failing.add(prompt_id); },
    hold(prompt_id) {
      let letGo;
      held[prompt_id] = new Promise(resolve => { letGo = resolve; });
      return letGo;
    },
  };
  const api = {
    addEventListener(name, listener) { (listeners[name] ??= []).push(listener); },
    async fetchApi(route) {
      const prompt_id = decodeURIComponent(/^\/impact\/prompt\/(.+)$/.exec(route)[1]);
      server.asked[prompt_id] = (server.asked[prompt_id] ?? 0) + 1;
      if (failing.has(prompt_id)) throw new TypeError('Failed to fetch');
      await held[prompt_id];
      const known = server.prompts[prompt_id];
      return {
        ok: Boolean(known),
        async json() {
          const given = structuredClone(known);
          server.gave[prompt_id] = new WeakRef(given.output);
          return given;
        },
      };
    },
  };
  const imports = { '../../scripts/app.js': { app }, '../../scripts/api.js': { api } };
  const module = new vm.SourceTextModule(source, { context });
  // Node 20 dies in the evaluation of an imported module whose object was collected after the link, so the test holds them.
  const linked = Object.fromEntries(Object.entries(imports).map(([specifier, exports]) => [specifier, new vm.SyntheticModule(Object.keys(exports), function () {
    for (const [key, value] of Object.entries(exports)) this.setExport(key, value);
  }, { context })]));
  await module.link(specifier => linked[specifier]);
  await module.evaluate();

  // The page handles a message when the server has answered about its prompt, and the messages before it are handled.
  let settled = Promise.resolve();
  const arrive = (name, detail) => {
    const handled = Promise.all((listeners[name] ?? []).map(listener => listener({ detail })));
    settled = Promise.all([settled, handled]);
    return handled;
  };
  // A message of a prompt of which the request failed is not handled, and the page says so.
  const lost = (name, detail) => assert.rejects(Promise.all(listeners[name].map(listener => listener({ detail }))), { message: 'Failed to fetch' });
  // What a test reads of the page, it reads when every message is handled and a frame was drawn.
  const settle = async () => { await settled; nextFrame?.(); };

  // The page queues what it shows, and the server names the prompt in every message about it.
  let queued = 0;
  const queue = (workflow = app.rootGraph.id, output = shown) => {
    const prompt_id = `prompt ${++queued}`;
    server.prompts[prompt_id] = { output: server.changes(structuredClone(output)), workflow };
    return prompt_id;
  };
  let stamp;
  const send = (name, detail = {}) => {
    if (name === 'execution_start') stamp = { prompt_id: detail.prompt_id ?? queue() };
    else if (!stamp) send('execution_start');
    return arrive(name, { ...stamp, ...detail });
  };
  // The server tells of a node that begins to run, and of one that is finished, with every node of the prompt that is no longer pending.
  // Of a node that begins to run it tells in a second message too, which the frontend passes on with the node alone.
  const states = {};
  const tells = (of, id, state) => {
    (states[of.prompt_id] ??= {})[id] = { state };
    return arrive('progress_state', { ...of, nodes: structuredClone(states[of.prompt_id]) });
  };
  const runsIn = (of, id) => {
    const told = tells(of, id, 'running');
    arrive('executing', id);
    states[of.prompt_id][id].state = 'finished';
    return told;
  };
  const finishesIn = (of, id) => tells(of, id, 'finished');
  const runs = id => { if (!stamp) send('execution_start'); return runsIn(stamp, id); };
  const finishes = id => finishesIn(stamp, id);
  const fail = (node_id, current_inputs) => send('execution_error', { node_id, node_type: shown[node_id].class_type, current_inputs });
  const shows = output => { shown = output; };
  const bubbles = () => area.children[0].children;
  const marks = async () => {
    await settle();
    return Array.from(head.children[1].textContent.matchAll(/data-node-id="(\w+)"/g), (match, index) => [match[1], bubbles()[index].textContent]);
  };
  const close = async index => { await settle(); bubbles()[index].children[0].listeners.click(); };
  return { send, arrive, lost, settle, queue, runs, runsIn, finishes, finishesIn, fail, shows, marks, close, app, api, server, layer: area.children[0] };
}

const NO_LINK = [['5', 'returned None: select is 3, input3 has no link']];

test('the select of a switch names an input without a link: the switch is marked and named', async () => {
  const page = await load(prompt(['4', 0]));
  page.runs('5');
  page.send('impact-switch-none', { node_id: '5', select: 3 });
  page.fail('8', { clip: [null], text: ['blurry'] });
  assert.deepEqual(await page.marks(), NO_LINK);
});

test('the next prompt takes the None from the cache, without the switch running: the mark is the same', async () => {
  const page = await load(prompt(['4', 0]));
  page.runs('5');
  page.send('impact-switch-none', { node_id: '5', select: 3 });
  page.send('execution_start');
  page.send('execution_cached', { nodes: ['4', '5'] });
  page.runs('8');
  page.fail('8', { clip: [null], text: ['blurry'] });
  assert.deepEqual(await page.marks(), NO_LINK);
});

test('the selected input of a switch gave None: the switch and the node linked to that input are marked', async () => {
  const page = await load(prompt(['4', 0], ['3', 0]));
  page.send('impact-switch-none', { node_id: '5', select: 1 });
  page.fail('8', { clip: [null], text: ['blurry'] });
  assert.deepEqual(await page.marks(), [['5', 'passed on the None of input1'], ['3', 'gave None to the Switch (Any)']]);
});

test('the node linked to the selected input is another switch: it is marked as the giver, and the way is not followed further', async () => {
  const page = await load(prompt(['4', 0], ['6', 0]));
  page.send('impact-switch-none', { node_id: '6', select: 3 });
  page.send('impact-switch-none', { node_id: '5', select: 1 });
  page.fail('8', { clip: [null], text: ['blurry'] });
  assert.deepEqual(await page.marks(), [['5', 'passed on the None of input1'], ['6', 'gave None to the Switch (Any)']]);
});

test('what a switch selected is not known: no mark', async () => {
  const page = await load(prompt(['4', 0]));
  page.send('impact-switch-none', { node_id: '5', select: 3 });
  page.send('execution_start');
  page.runs('5');
  page.fail('8', { clip: [null], text: ['blurry'] });
  assert.deepEqual(await page.marks(), []);
});

test('a select that is a widget value tells without the switch', async () => {
  const page = await load(prompt(3));
  page.fail('8', { clip: [null], text: ['blurry'] });
  assert.deepEqual(await page.marks(), NO_LINK);
});

test('an error that is not about a None of a switch gets no mark', async () => {
  const page = await load(prompt(['4', 0]));
  page.send('impact-switch-none', { node_id: '5', select: 3 });
  page.fail('9', { vae: ['<VAE>'], samples: ['<latent>'] });
  page.fail('9', { vae: [null] });
  assert.deepEqual(await page.marks(), []);
});

test('the marks go when the next prompt starts', async () => {
  const page = await load(prompt(['4', 0]));
  page.send('impact-switch-none', { node_id: '5', select: 3 });
  page.fail('8', { clip: [null], text: ['blurry'] });
  assert.deepEqual(await page.marks(), NO_LINK);
  page.send('execution_start');
  assert.deepEqual(await page.marks(), []);
});

test('the x of a bubble removes that mark and leaves the other', async () => {
  const page = await load(prompt(['4', 0], ['3', 0]));
  page.send('impact-switch-none', { node_id: '5', select: 1 });
  page.fail('8', { clip: [null], text: ['blurry'] });
  await page.close(0);
  assert.deepEqual(await page.marks(), [['3', 'gave None to the Switch (Any)']]);
});

const UNPAIRED = 'returned mask1 unchanged: mask1 is a batch of 2 and mask2 a batch of 3';

test('the server warns of a node: the node is marked with the text', async () => {
  const page = await load(prompt(['4', 0]));
  page.send('execution_start');
  page.runs('9');
  page.send('impact-node-warning', { node_id: '9', text: UNPAIRED });
  assert.deepEqual(await page.marks(), [['9', UNPAIRED]]);
});

test('the next prompt takes the result of that node from the cache: the mark is the same', async () => {
  const page = await load(prompt(['4', 0]));
  page.runs('9');
  page.send('impact-node-warning', { node_id: '9', text: UNPAIRED });
  page.send('execution_start');
  assert.deepEqual(await page.marks(), []);
  page.send('execution_cached', { nodes: ['1', '9'] });
  assert.deepEqual(await page.marks(), [['9', UNPAIRED]]);
});

test('the node runs again and the server does not warn: no mark, and none from the cache after it', async () => {
  const page = await load(prompt(['4', 0]));
  page.send('impact-node-warning', { node_id: '9', text: UNPAIRED });
  page.send('execution_start');
  page.runs('9');
  page.send('execution_start');
  page.send('execution_cached', { nodes: ['9'] });
  assert.deepEqual(await page.marks(), []);
});

for (const legacy of ['LatentSwitch', 'SEGSSwitch']) {
  test(`${legacy}, the same node under its legacy id, is marked as Switch (Any) is`, async () => {
    const output = prompt(['4', 0], ['3', 0]);
    output[5].class_type = legacy;
    const page = await load(output);
    page.send('impact-switch-none', { node_id: '5', select: 3 });
    page.fail('8', { clip: [null], text: ['blurry'] });
    assert.deepEqual(await page.marks(), NO_LINK);
  });
}

// What the page knows of a prompt is what the server ran.
const SEEDED = seed => ({ ...prompt(['4', 0]), 1: { class_type: 'ImpactWildcardProcessor', inputs: { wildcard_text: 'a cat', seed } } });
const withoutTheSeed = output => { output[1].inputs.seed = 0; return output; };

test('a handler on the server changes the prompt on its way in, so that two prompts of the page are one for the server: the node from the cache has its mark', async () => {
  const page = await load(SEEDED(7));
  page.server.changes = withoutTheSeed;
  page.runs('9');
  page.send('impact-node-warning', { node_id: '9', text: UNPAIRED });
  page.shows(SEEDED(8));
  page.send('execution_start');
  page.send('execution_cached', { nodes: ['1', '9'] });
  assert.deepEqual(await page.marks(), [['9', UNPAIRED]]);
});

test('behind a node that the server changed, a switch gives None and comes from the cache in the next prompt: the failure is explained', async () => {
  const page = await load(SEEDED(7));
  page.server.changes = withoutTheSeed;
  page.runs('5');
  page.send('impact-switch-none', { node_id: '5', select: 3 });
  page.shows(SEEDED(8));
  page.send('execution_start');
  page.send('execution_cached', { nodes: ['1', '4', '5'] });
  page.fail('8', { clip: [null], text: ['blurry'] });
  assert.deepEqual(await page.marks(), NO_LINK);
});

test('the page asks the server of a prompt once, whatever arrives of it, and again of the next', async () => {
  const page = await load(prompt(['4', 0]));
  page.runs('9');
  page.send('impact-node-warning', { node_id: '9', text: UNPAIRED });
  page.send('execution_success');
  page.send('execution_start');
  page.send('execution_cached', { nodes: ['9'] });
  await page.settle();
  assert.deepEqual(page.server.asked, { 'prompt 1': 1, 'prompt 2': 1 });
});

test('every message of a prompt arrives before the server has answered about it: they are handled when it has, in their order', async () => {
  const page = await load(prompt(['4', 0]));
  const answer = page.server.hold('prompt 1');
  page.runs('9');
  page.send('impact-node-warning', { node_id: '9', text: 'first' });
  page.send('impact-node-warning', { node_id: '9', text: 'second' });
  page.send('execution_success');
  answer();
  assert.deepEqual(await page.marks(), [['9', 'first\nsecond']]);
});

test('the server answers about a later prompt first: the messages are still handled in the order in which they arrived', async () => {
  const page = await load(prompt(['4', 0]));
  const [first, second] = ['prompt 1', 'prompt 2'].map(page.server.hold);
  page.runs('9');
  page.send('impact-node-warning', { node_id: '9', text: UNPAIRED });
  page.send('execution_start');
  assert.deepEqual(page.server.asked, { 'prompt 1': 1, 'prompt 2': 1 }, 'the page asks of a prompt when its first message arrives, not when the messages before it are handled');
  second();
  await new Promise(resolve => setImmediate(resolve));
  first();
  assert.deepEqual(await page.marks(), [], 'the start of the second prompt took the mark of the first away');
});

const LAYER = { left: 50, top: 40, bottom: 940 };

async function loadOnCanvas() {
  let node, framed;
  const strokeStyles = {};
  const canvas = { ds: { scale: 1, offset: [0, 0] } };
  const graph = { getNodeById: () => node };
  const withNode = (type, inputs = { mask1: ['1', 1] }) => ({ ...prompt(['4', 0]), 9: { class_type: type, inputs } });
  let page;
  const open = (workflow, ...node9) => {
    if (node) node.graph = null;
    graph.id = workflow;
    node = {
      id: 9, graph, pos: [100, 200], strokeStyles,
      getBounding() { return [this.pos[0], this.pos[1] - 30, 210, 90]; },
      setDirtyCanvas() { framed = Object.values(strokeStyles).some(style => style.call(this)?.color === '#f5a623'); },
    };
    page?.shows(withNode(...node9));
  };
  open('first', 'AddMask');
  page = await load(withNode('AddMask'), { graph, canvas, page: { LiteGraph: { vueNodesMode: false }, document: { createElement: element, head: element(), querySelector: () => null } } });
  page.layer.getBoundingClientRect = () => LAYER;
  const bubbles = async () => {
    await page.settle();
    return page.layer.children.filter(bubble => !bubble.hidden)
      .map(({ textContent, style }) => ({ text: textContent, left: LAYER.left + parseFloat(style.left), bottom: LAYER.bottom - parseFloat(style.bottom) }));
  };
  const texts = async () => (await bubbles()).map(bubble => bubble.text);
  const warn = (...given) => given.forEach(text => page.send('impact-node-warning', { node_id: '9', text }));
  const runFromCache = () => {
    page.send('execution_start');
    page.send('execution_cached', { nodes: ['9'] });
  };
  return { ...page, open, node: () => node, bubbles, texts, warn, runFromCache, framed: async () => { await page.settle(); return framed; } };
}

test('on the classic canvas the node gets a frame, and the bubble stands above the left end of its title', async () => {
  const page = await loadOnCanvas();
  page.warn(UNPAIRED);
  assert.deepEqual(await page.bubbles(), [{ text: UNPAIRED, left: 150, bottom: 196 }]);
  assert.equal(await page.framed(), true);
});

test('on the classic canvas the bubble follows the node when the canvas is panned and zoomed and the node is dragged', async () => {
  const page = await loadOnCanvas();
  page.warn(UNPAIRED);
  await page.settle();
  page.app.canvas.ds.offset = [30, 60];
  assert.deepEqual(await page.bubbles(), [{ text: UNPAIRED, left: 180, bottom: 256 }]);
  page.app.canvas.ds.scale = 0.5;
  assert.deepEqual(await page.bubbles(), [{ text: UNPAIRED, left: 115, bottom: 141 }]);
  page.node().pos = [300, 400];
  assert.deepEqual(await page.bubbles(), [{ text: UNPAIRED, left: 215, bottom: 241 }]);
});

test('on the classic canvas an undo makes a new node: the frame and the bubble are on it, and follow it', async () => {
  const page = await loadOnCanvas();
  page.warn(UNPAIRED);
  await page.settle();
  page.open('first', 'AddMask');
  page.node().pos = [300, 400];
  assert.deepEqual(await page.bubbles(), [{ text: UNPAIRED, left: 350, bottom: 396 }]);
  assert.equal(await page.framed(), true);
});

test('on the classic canvas the bubble is hidden while another graph is open', async () => {
  const page = await loadOnCanvas();
  page.warn(UNPAIRED);
  await page.settle();
  page.app.canvas.graph = {};
  assert.deepEqual(await page.bubbles(), []);
  page.app.canvas.graph = page.node().graph;
  assert.equal((await page.bubbles()).length, 1);
});

test('on the classic canvas the x removes the mark and the frame', async () => {
  const page = await loadOnCanvas();
  page.warn(UNPAIRED);
  await page.close(0);
  assert.deepEqual(await page.bubbles(), []);
  assert.equal(await page.framed(), false);
});

test('on the classic canvas the marks go when the next prompt starts', async () => {
  const page = await loadOnCanvas();
  page.warn(UNPAIRED);
  assert.equal(await page.framed(), true);
  page.send('execution_start');
  assert.deepEqual(await page.bubbles(), []);
  assert.equal(await page.framed(), false);
});

test('the same text several times in one run gives one mark with one line', async () => {
  const page = await loadOnCanvas();
  page.warn(UNPAIRED, UNPAIRED, UNPAIRED);
  assert.deepEqual(await page.texts(), [UNPAIRED]);
});

test('two texts that alternate give one mark with two lines, its x removes both, and the cached node gets both again', async () => {
  const page = await loadOnCanvas();
  page.warn('first', 'second', 'first', 'second');
  assert.deepEqual(await page.texts(), ['first\nsecond']);
  await page.close(0);
  assert.deepEqual(await page.texts(), []);
  page.runFromCache();
  assert.deepEqual(await page.texts(), ['first\nsecond']);
});

test('a later run of the node starts without the texts of the run before', async () => {
  const page = await loadOnCanvas();
  page.warn('first', 'second');
  page.send('execution_start');
  page.runs('9');
  page.warn('second');
  assert.deepEqual(await page.texts(), ['second']);
});

test('another workflow has another node under the id of a warned node and takes it from the cache: no mark', async () => {
  const page = await loadOnCanvas();
  page.warn(UNPAIRED);
  page.open('second', 'AddMask', { mask1: ['1', 0] });
  page.runFromCache();
  assert.deepEqual(await page.texts(), []);
  page.open('first', 'AddMask');
  page.runFromCache();
  assert.deepEqual(await page.texts(), [UNPAIRED]);
});

test('a copy of the workflow in another tab takes the result of the warned node from the cache: its node is marked too', async () => {
  const page = await loadOnCanvas();
  page.warn(UNPAIRED);
  page.open('a copy', 'AddMask');
  page.runFromCache();
  assert.deepEqual(await page.texts(), [UNPAIRED]);
});

test('the node before a warned node gets another value, and the warned node is taken from the cache of that: no mark', async () => {
  const page = await loadOnCanvas();
  page.warn(UNPAIRED);
  page.shows({ ...prompt(['4', 0]), 1: { class_type: 'CheckpointLoaderSimple', inputs: { ckpt_name: 'another' } }, 9: { class_type: 'AddMask', inputs: { mask1: ['1', 1] } } });
  page.runFromCache();
  assert.deepEqual(await page.texts(), []);
});

test('a value that is a list is not a link: two nodes that differ in one are not the same', async () => {
  const page = await loadOnCanvas();
  page.open('first', 'AddMask', { sizes: ['3', 2, 8] });
  page.warn(UNPAIRED);
  page.open('first', 'AddMask', { sizes: ['3', 2, 9] });
  page.runFromCache();
  assert.deepEqual(await page.texts(), []);
});

test('the same value in another input is not the same node', async () => {
  const page = await loadOnCanvas();
  page.open('first', 'AddMask', { mask1: ['1', 1] });
  page.warn(UNPAIRED);
  page.open('first', 'AddMask', { mask2: ['1', 1] });
  page.runFromCache();
  assert.deepEqual(await page.texts(), []);
});

test('the server takes two nodes for the same whatever the order of their inputs in the prompt, and so does the page', async () => {
  const page = await loadOnCanvas();
  page.open('first', 'AddMask', { mask1: ['1', 1], mask2: ['1', 2] });
  page.warn(UNPAIRED);
  page.open('first', 'AddMask', { mask2: ['1', 2], mask1: ['1', 1] });
  page.runFromCache();
  assert.deepEqual(await page.texts(), [UNPAIRED]);
});

test('a server that keeps older results takes a node from the cache with the inputs of the prompt before the last: it has the mark of those inputs', async () => {
  const page = await loadOnCanvas();
  page.warn(UNPAIRED);
  page.open('first', 'AddMask', { mask1: ['1', 0] });
  page.send('execution_start');
  page.runs('9');
  assert.deepEqual(await page.texts(), []);
  page.open('first', 'AddMask');
  page.runFromCache();
  assert.deepEqual(await page.texts(), [UNPAIRED]);
});

test('the page keeps what the last thousand results told, as the server drops old results', async () => {
  const page = await loadOnCanvas();
  for (let seed = 0; seed <= 1000; seed++) {
    page.open('first', 'AddMask', { seed });
    page.send('execution_start');
    page.warn(UNPAIRED);
  }
  page.runFromCache();
  assert.deepEqual(await page.texts(), [UNPAIRED], 'the last');
  page.open('first', 'AddMask', { seed: 1 });
  page.runFromCache();
  assert.deepEqual(await page.texts(), [UNPAIRED], 'the oldest that is kept');
  page.open('first', 'AddMask', { seed: 0 });
  page.runFromCache();
  assert.deepEqual(await page.texts(), [], 'the one before');
});

test('a node of another type takes the id of a warned node in the same workflow: no mark', async () => {
  const page = await loadOnCanvas();
  page.warn(UNPAIRED);
  page.open('first', 'SubtractMask');
  page.runFromCache();
  assert.deepEqual(await page.texts(), []);
});

test('a switch of another workflow has the id of a switch that returned None: its select is not taken from that one', async () => {
  const page = await load(prompt(['4', 0]));
  page.send('impact-switch-none', { node_id: '5', select: 3 });
  page.shows({ ...prompt(['4', 0]), 4: { class_type: 'ImpactInt', inputs: { value: 1 } } });
  page.send('execution_start');
  page.send('execution_cached', { nodes: ['4', '5'] });
  page.fail('8', { clip: [null], text: ['blurry'] });
  assert.deepEqual(await page.marks(), []);
});

test('a node that ran is told as finished with every later message: the x of its mark holds', async () => {
  const page = await loadOnCanvas();
  page.runs('9');
  page.warn(UNPAIRED);
  await page.close(0);
  page.runs('8');
  page.finishes('8');
  assert.deepEqual(await page.texts(), []);
});

test('a node that was among the cached nodes at the start is told as finished later: the x of its mark holds', async () => {
  const page = await loadOnCanvas();
  page.warn(UNPAIRED);
  page.runFromCache();
  await page.close(0);
  page.finishes('9');
  assert.deepEqual(await page.texts(), []);
});

async function loadTabs() {
  const page = await load(prompt(['4', 0]));
  const graphs = {};
  // The two workflows have the same nodes under the same ids, with another checkpoint.
  const graphOf = workflow => ({ ...prompt(['4', 0]), 1: { class_type: 'CheckpointLoaderSimple', inputs: { ckpt_name: workflow } } });
  const make = workflow => {
    const graph = graphs[workflow] = { id: workflow };
    const nodes = Object.fromEntries(Object.keys(prompt(1)).map(id => [id, { id, graph, strokeStyles: {}, setDirtyCanvas() {} }]));
    graph.getNodeById = id => nodes[id];
  };
  const show = workflow => {
    page.app.rootGraph = page.app.canvas.graph = graphs[workflow];
    page.shows(graphOf(workflow));
  };
  const queue = (workflow, output = graphOf(workflow)) => page.queue(workflow, output);
  const start = prompt_id => page.send('execution_start', { prompt_id });
  const run = (...queued) => {
    const prompt_id = queue(...queued);
    start(prompt_id);
    return prompt_id;
  };
  const runFromCache = (...queued) => { run(...queued); page.send('execution_cached', { nodes: ['5', '9'] }); };
  const warn = () => { page.runs('9'); page.send('impact-node-warning', { node_id: '9', text: UNPAIRED }); };
  const giveNone = () => { page.runs('5'); page.send('impact-switch-none', { node_id: '5', select: 3 }); };
  const fail = () => page.fail('8', { clip: [null], text: ['blurry'] });
  const marks = async () => {
    const framed = await page.marks();
    const texts = page.layer.children.filter(bubble => !bubble.hidden).map(bubble => bubble.textContent);
    return framed.map(([id], index) => [id, texts[index]]);
  };
  make('aaa');
  make('bbb');
  show('aaa');
  return { ...page, graphOf, make, show, queue, start, run, runFromCache, warn, giveNone, fail, marks };
}

const WARNED = [['9', UNPAIRED]];

test('a warning that arrives while another workflow is shown marks nothing there, and the workflow that ran shows it when it comes back', async () => {
  const page = await loadTabs();
  page.run('aaa');
  page.show('bbb');
  page.warn();
  assert.deepEqual(await page.marks(), []);
  page.show('aaa');
  assert.deepEqual(await page.marks(), WARNED);
  page.show('bbb');
  assert.deepEqual(await page.marks(), []);
});

test('that warning is kept for the node that warned, not for the node with its id in the workflow that was shown', async () => {
  const page = await loadTabs();
  page.run('aaa');
  page.show('bbb');
  page.warn();
  page.runFromCache('bbb');
  assert.deepEqual(await page.marks(), []);
  page.show('aaa');
  page.run('aaa');
  assert.deepEqual(await page.marks(), []);
  page.send('execution_cached', { nodes: ['9'] });
  assert.deepEqual(await page.marks(), WARNED);
});

test('a node that runs again while another workflow is shown forgets its own warning, not the one of the node shown', async () => {
  const page = await loadTabs();
  for (const workflow of ['aaa', 'bbb']) {
    page.show(workflow);
    page.run(workflow);
    page.warn();
  }
  page.run('aaa');
  page.runs('9');
  page.runFromCache('bbb');
  assert.deepEqual(await page.marks(), WARNED);
  page.show('aaa');
  page.runFromCache('aaa');
  assert.deepEqual(await page.marks(), []);
});

test('a run that fails on the None of a switch while another workflow is shown marks the switch of the workflow that ran', async () => {
  const page = await loadTabs();
  page.run('aaa');
  page.show('bbb');
  page.giveNone();
  page.fail();
  assert.deepEqual(await page.marks(), []);
  page.show('aaa');
  assert.deepEqual(await page.marks(), NO_LINK);
});

test('the None of that switch is kept for the switch that gave it, not for the switch with its id in the workflow that was shown', async () => {
  const page = await loadTabs();
  page.run('aaa');
  page.show('bbb');
  page.giveNone();
  page.runFromCache('bbb');
  page.fail();
  assert.deepEqual(await page.marks(), []);
  page.show('aaa');
  page.runFromCache('aaa');
  page.fail();
  assert.deepEqual(await page.marks(), NO_LINK);
});

test('the links of the prompt that ran tell which node gave None, not those of the workflow that is shown', async () => {
  const page = await loadTabs();
  page.run('aaa', { ...page.graphOf('aaa'), 5: { class_type: 'ImpactSwitch', inputs: { select: ['4', 0], input1: ['3', 0], input2: ['1', 1] } } });
  page.show('bbb');
  page.send('impact-switch-none', { node_id: '5', select: 1 });
  page.fail();
  page.show('aaa');
  assert.deepEqual(await page.marks(), [['5', 'passed on the None of input1'], ['3', 'gave None to the Switch (Any)']]);
});

test('the start of a prompt clears the marks of its own workflow, shown or not', async () => {
  const page = await loadTabs();
  page.run('aaa');
  page.warn();
  page.show('bbb');
  page.run('bbb');
  page.show('aaa');
  assert.deepEqual(await page.marks(), WARNED);
  page.show('bbb');
  page.run('aaa');
  page.show('aaa');
  assert.deepEqual(await page.marks(), []);
});

test('two workflows are queued and then both run: each gets its own warning', async () => {
  const page = await loadTabs();
  const first = page.queue('aaa');
  page.show('bbb');
  const second = page.queue('bbb');
  page.start(first);
  page.warn();
  page.start(second);
  assert.deepEqual(await page.marks(), []);
  page.send('impact-node-warning', { node_id: '9', text: 'of bbb' });
  assert.deepEqual(await page.marks(), [['9', 'of bbb']]);
  page.show('aaa');
  assert.deepEqual(await page.marks(), WARNED);
});

const NO_LONGER_KNOWN = { prompt_id: 'its history was cleared' };

test('a warning of a prompt that the server does not know marks no workflow, also not one that the message names', async () => {
  const page = await loadTabs();
  page.run('aaa');
  page.arrive('impact-node-warning', { node_id: '9', text: UNPAIRED, workflow_id: 'aaa', ...NO_LONGER_KNOWN });
  assert.deepEqual(await page.marks(), []);
  page.show('bbb');
  assert.deepEqual(await page.marks(), []);
  page.runFromCache('aaa');
  page.show('aaa');
  assert.deepEqual(await page.marks(), []);
});

test('a failure on the None of a switch in a prompt that the server does not know is not explained, also not by the graph that is shown', async () => {
  const page = await loadTabs();
  page.shows({ ...page.graphOf('aaa'), 5: { class_type: 'ImpactSwitch', inputs: { select: 3, input1: ['1', 1] } } });
  page.arrive('impact-switch-none', { node_id: '5', select: 3, workflow_id: 'aaa', ...NO_LONGER_KNOWN });
  page.arrive('execution_error', { node_id: '8', node_type: 'CLIPTextEncode', current_inputs: { clip: [null], text: ['blurry'] }, workflow_id: 'aaa', ...NO_LONGER_KNOWN });
  assert.deepEqual(await page.marks(), []);
});

test('a status without a detail, which the frontend tells when the connection is lost, does not stop the page', async () => {
  const page = await loadTabs();
  page.run('aaa');
  page.arrive('status', null);
  page.warn();
  assert.deepEqual(await page.marks(), WARNED);
});

test('the request about a prompt fails: nothing of that prompt is marked, and the next prompt is marked as ever', async () => {
  const page = await loadTabs();
  const prompt_id = page.queue('aaa');
  page.server.fails(prompt_id);
  await page.lost('execution_start', { prompt_id });
  await page.lost('impact-node-warning', { node_id: '9', text: UNPAIRED, prompt_id });
  assert.deepEqual(await page.marks(), []);
  assert.equal(page.server.asked[prompt_id], 1);
  page.run('aaa');
  page.warn();
  assert.deepEqual(await page.marks(), WARNED);
});

// The page is loaded anew while a prompt of its own runs: it has nothing of that prompt, and the first message it gets is not the start.
test('the page is loaded anew while its prompt runs, and a node warns while another workflow is shown: the warning comes back when the node is taken from the cache', async () => {
  const page = await loadTabs();
  page.show('bbb');
  const running = { prompt_id: page.queue('aaa') };
  page.runsIn(running, '9');
  page.arrive('impact-node-warning', { node_id: '9', text: UNPAIRED, ...running });
  assert.deepEqual(await page.marks(), []);
  page.show('aaa');
  assert.deepEqual(await page.marks(), WARNED);
  page.runFromCache('aaa');
  assert.deepEqual(await page.marks(), WARNED);
});

test('the page is loaded anew while its prompt runs, and the prompt fails on the None of a switch while another workflow is shown: its own workflow tells why', async () => {
  const page = await loadTabs();
  page.show('bbb');
  const running = { prompt_id: page.queue('aaa') };
  page.arrive('impact-switch-none', { node_id: '5', select: 3, ...running });
  page.arrive('execution_error', { node_id: '8', node_type: 'CLIPTextEncode', current_inputs: { clip: [null], text: ['blurry'] }, ...running });
  assert.deepEqual(await page.marks(), []);
  page.show('aaa');
  assert.deepEqual(await page.marks(), NO_LINK);
});

test('the page is loaded anew after some nodes of its prompt ran: they are told as finished, and nothing is marked for them', async () => {
  const page = await loadTabs();
  const running = { prompt_id: page.queue('aaa') };
  page.finishesIn(running, '9');
  assert.deepEqual(await page.marks(), []);
});

test('the x of a mark holds when the node warns of the same again in that run', async () => {
  const page = await loadTabs();
  page.run('aaa');
  page.warn();
  assert.deepEqual(await page.marks(), WARNED);
  await page.close(0);
  page.send('impact-node-warning', { node_id: '9', text: UNPAIRED });
  assert.deepEqual(await page.marks(), []);
});

// ComfyUI tells every page of the nodes that run in a prompt without a client, and of nothing else of it.
test('a script runs a prompt in which another node has the id of a warned node: the page keeps what its own node warned of', async () => {
  const page = await loadTabs();
  page.run('aaa');
  page.warn();
  const ofAScript = { prompt_id: page.queue(undefined, { ...page.graphOf('aaa'), 9: { class_type: 'VAEEncode', inputs: {} } }) };
  page.runsIn(ofAScript, '9');
  page.runFromCache('aaa');
  assert.deepEqual(await page.marks(), WARNED);
});

test('a script runs the warned node again, and the page is not told what it warned of then: nothing is kept of the result before', async () => {
  const page = await loadTabs();
  page.run('aaa');
  page.warn();
  const ofAScript = { prompt_id: page.queue(undefined, page.graphOf('aaa')) };
  page.runsIn(ofAScript, '9');
  page.runFromCache('aaa');
  assert.deepEqual(await page.marks(), []);
});

test('the server tells again that a node runs, with each step of its progress: what the node warned of in this run is kept', async () => {
  const page = await loadTabs();
  page.run('aaa');
  page.warn();
  page.send('progress_state', { nodes: { 9: { state: 'running' } } });
  page.runFromCache('aaa');
  assert.deepEqual(await page.marks(), WARNED);
});

test('a node of another type takes the id of a warned node in a workflow that is not shown: no mark', async () => {
  const page = await loadTabs();
  page.run('aaa');
  page.warn();
  const changed = page.graphOf('aaa');
  changed[9].class_type = 'VAEEncode';
  const queued = page.queue('aaa', changed);
  page.show('bbb');
  page.start(queued);
  page.send('execution_cached', { nodes: ['9'] });
  page.show('aaa');
  assert.deepEqual(await page.marks(), []);
});

test('a frontend that makes new nodes when a workflow comes back shows the mark on the new node', async () => {
  const page = await loadTabs();
  page.run('aaa');
  page.warn();
  assert.deepEqual(await page.marks(), WARNED);
  page.show('bbb');
  assert.deepEqual(await page.marks(), []);
  page.make('aaa');
  page.show('aaa');
  assert.deepEqual(await page.marks(), WARNED);
});

test('an undo makes new nodes: the mark is on the new node, and the next warning of the run too', async () => {
  const page = await loadTabs();
  page.run('aaa');
  page.warn();
  assert.deepEqual(await page.marks(), WARNED);
  page.make('aaa');
  page.show('aaa');
  assert.deepEqual(await page.marks(), WARNED);
  page.send('impact-node-warning', { node_id: '9', text: 'second' });
  assert.deepEqual(await page.marks(), [['9', `${UNPAIRED}\nsecond`]]);
});

test('an equal node of the same prompt made the result of a node, which is told as finished without having run: both are marked, and the x of the second holds', async () => {
  const page = await loadTabs();
  const twin = { class_type: 'AddMask', inputs: { mask1: ['1', 1] } };
  page.run('aaa', { ...page.graphOf('aaa'), 8: twin, 9: twin });
  page.send('execution_cached', { nodes: [] });
  page.runs('8');
  page.send('impact-node-warning', { node_id: '8', text: UNPAIRED });
  assert.deepEqual(await page.marks(), [['8', UNPAIRED]]);
  page.finishes('9');
  assert.deepEqual(await page.marks(), [['8', UNPAIRED], ['9', UNPAIRED]]);
  await page.close(1);
  page.runs('1');
  assert.deepEqual(await page.marks(), [['8', UNPAIRED]]);
});

// ComfyUI starts a second prompt while the first waits for an async node (--max-concurrent-workflows above 1), and names the prompt in every message of either.
function inFlight(page, workflow, output) {
  const prompt = { prompt_id: page.queue(workflow, output) };
  const send = (name, detail) => page.arrive(name, { ...prompt, ...detail });
  send('execution_start');
  return { send, runs: id => page.runsIn(prompt, id), finishes: id => page.finishesIn(prompt, id) };
}

const twoInFlight = page => ({ first: inFlight(page, 'aaa'), second: inFlight(page, 'bbb') });

const FAILS_ON_NONE = { node_id: '8', node_type: 'CLIPTextEncode', current_inputs: { clip: [null], text: ['blurry'] } };

test('two prompts are in flight, and a node of the first warns of the same as in its run before: the node is marked', async () => {
  const page = await loadTabs();
  page.run('aaa');
  page.warn();
  const { first } = twoInFlight(page);
  assert.deepEqual(await page.marks(), []);
  first.runs('9');
  first.send('impact-node-warning', { node_id: '9', text: UNPAIRED });
  assert.deepEqual(await page.marks(), WARNED);
});

test('two prompts are in flight, and a node of the first runs: the second keeps what its own node of that id warned of', async () => {
  const page = await loadTabs();
  page.show('bbb');
  page.run('bbb');
  page.warn();
  const { first, second } = twoInFlight(page);
  first.runs('9');
  second.send('execution_cached', { nodes: ['9'] });
  assert.deepEqual(await page.marks(), WARNED);
});

test('two prompts are in flight, and a node of the first warns while the workflow of the second is shown: the warning comes back when the node is taken from the cache', async () => {
  const page = await loadTabs();
  const { first } = twoInFlight(page);
  page.show('bbb');
  first.runs('9');
  first.send('impact-node-warning', { node_id: '9', text: UNPAIRED });
  assert.deepEqual(await page.marks(), []);
  page.show('aaa');
  assert.deepEqual(await page.marks(), WARNED);
  page.runFromCache('aaa');
  assert.deepEqual(await page.marks(), WARNED);
});

test('two prompts are in flight, and the first fails on the None of a switch while the workflow of the second is shown: the workflow of the first tells why', async () => {
  const page = await loadTabs();
  const { first } = twoInFlight(page);
  page.show('bbb');
  first.runs('5');
  first.send('impact-switch-none', { node_id: '5', select: 3 });
  first.send('execution_error', FAILS_ON_NONE);
  assert.deepEqual(await page.marks(), []);
  page.show('aaa');
  assert.deepEqual(await page.marks(), NO_LINK);
});

test('a copy of a workflow is in flight with it, and takes the result of the warned node from the cache after its own start: its node is marked too', async () => {
  const page = await loadTabs();
  const first = inFlight(page, 'aaa');
  const copy = inFlight(page, 'bbb', page.graphOf('aaa'));
  copy.send('execution_cached', { nodes: [] });
  first.runs('9');
  first.send('impact-node-warning', { node_id: '9', text: UNPAIRED });
  copy.finishes('9');
  assert.deepEqual(await page.marks(), WARNED);
  page.show('bbb');
  assert.deepEqual(await page.marks(), WARNED);
  page.runFromCache('bbb', page.graphOf('aaa'));
  assert.deepEqual(await page.marks(), WARNED, 'what the node warned of is still kept for the prompt after');
});

const selects = (page, value) => ({ ...page.graphOf('aaa'), 4: { class_type: 'ImpactInt', inputs: { value } } });

test('one workflow is queued twice with another select, and both prompts are in flight: the failure of the first is explained with its own select', async () => {
  const page = await loadTabs();
  const first = inFlight(page, 'aaa', selects(page, 3));
  first.runs('5');
  first.send('impact-switch-none', { node_id: '5', select: 3 });
  const second = inFlight(page, 'aaa', selects(page, 4));
  second.runs('5');
  second.send('impact-switch-none', { node_id: '5', select: 4 });
  first.send('execution_error', FAILS_ON_NONE);
  assert.deepEqual(await page.marks(), NO_LINK);
});

test('one workflow is queued twice, and the switch of the second prompt gives a value: the failure of the first is still explained', async () => {
  const page = await loadTabs();
  const first = inFlight(page, 'aaa', selects(page, 3));
  first.runs('5');
  first.send('impact-switch-none', { node_id: '5', select: 3 });
  const second = inFlight(page, 'aaa', selects(page, 1));
  second.runs('5');
  first.send('execution_error', FAILS_ON_NONE);
  assert.deepEqual(await page.marks(), NO_LINK);
});

test('a server that keeps older results takes a switch from the cache with the select of the prompt before the last: the failure is explained with that select', async () => {
  const page = await loadTabs();
  for (const select of [3, 4]) {
    page.run('aaa', selects(page, select));
    page.runs('5');
    page.send('impact-switch-none', { node_id: '5', select });
    page.fail();
  }
  page.runFromCache('aaa', selects(page, 3));
  page.fail();
  assert.deepEqual(await page.marks(), NO_LINK);
});

test('a node that was blocked with a message is told as an error while its prompt goes on: the page still knows which nodes of the prompt it saw run', async () => {
  const page = await loadTabs();
  const first = inFlight(page, 'aaa');
  first.runs('9');
  first.send('impact-node-warning', { node_id: '9', text: UNPAIRED });
  await page.close(0);
  first.send('execution_error', { node_id: '3', node_type: 'ImpactConditionalBranchSelMode', exception_type: 'ExecutionBlocked', exception_message: 'Execution Blocked: not today', current_inputs: [] });
  await page.settle();
  first.runs('5');
  first.send('impact-switch-none', { node_id: '5', select: 3 });
  first.send('execution_error', FAILS_ON_NONE);
  assert.deepEqual(await page.marks(), NO_LINK);
});

// The page must not hold the graph of a prompt that has ended: it is the whole workflow, once for each prompt.
v8.setFlagsFromString('--expose-gc');
const collect = vm.runInNewContext('gc');

async function holdsTheGraphOf(page, prompt_id) {
  await page.settle();
  await new Promise(resolve => setImmediate(resolve));
  collect();
  return page.server.gave[prompt_id]?.deref() !== undefined;
}

for (const end of ['execution_success', 'execution_interrupted', 'execution_error']) {
  test(`the page lets go of the graph of a prompt that has ended with ${end}, and keeps what its node warned of`, async () => {
    const page = await loadTabs();
    const prompt_id = page.run('aaa');
    page.warn();
    assert.equal(await holdsTheGraphOf(page, prompt_id), true, 'while the prompt runs');
    page.send(end);
    assert.equal(await holdsTheGraphOf(page, prompt_id), false);
    page.runFromCache('aaa');
    assert.deepEqual(await page.marks(), WARNED);
  });
}

test('the page is not told the end of a prompt without a client: it lets go of its graph when the server has nothing left to run', async () => {
  const page = await loadTabs();
  const ofAScript = { prompt_id: page.queue(undefined, page.graphOf('aaa')) };
  page.runsIn(ofAScript, '9');
  page.arrive('status', { exec_info: { queue_remaining: 1 } });
  assert.equal(await holdsTheGraphOf(page, ofAScript.prompt_id), true, 'while it runs');
  page.arrive('status', { exec_info: { queue_remaining: 0 } });
  assert.equal(await holdsTheGraphOf(page, ofAScript.prompt_id), false);
});
