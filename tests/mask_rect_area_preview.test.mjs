import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import vm from 'node:vm';

const LiteGraph = { WIDGET_OUTLINE_COLOR: '#666', WIDGET_BGCOLOR: '#222', WIDGET_TEXT_COLOR: '#DDD', NODE_SELECTED_TITLE_COLOR: '#FFF', NODE_SLOT_HEIGHT: 20 };

async function extension(file) {
  let registered;
  const app = { registerExtension(value) { registered = value; }, canvas: {}, ui: { dialog: { show() {} } } };
  const context = vm.createContext({ LiteGraph, document: { createElement: () => ({ style: {} }), body: { appendChild() {} } } });
  const modules = new Map();
  async function load(path) {
    if (!modules.has(path)) {
      const values = path === '../../scripts/app.js' ? { app } : path === '../../scripts/api.js' ? { api: { addEventListener() {} } } : null;
      modules.set(path, values
        ? new vm.SyntheticModule(Object.keys(values), function () { for (const [key, value] of Object.entries(values)) this.setExport(key, value); }, { context })
        : new vm.SourceTextModule(await readFile(new URL(`../js/${path}`, import.meta.url), 'utf8'), { context }));
    }
    return modules.get(path);
  }
  const module = await load(file);
  await module.link(load);
  await module.evaluate();
  return registered;
}

// Sources of a link: an Int the page reads, and nodes whose output is known only during the run.
const SOURCES = {
  int: value => ({ widgets: [{ name: 'value', value }] }),
  intWithLinkedValue: value => ({ widgets: [{ name: 'value', value }], inputs: [{ name: 'value', link: 7 }] }),
  randomInt: () => ({ widgets: [{ name: 'min', value: 54 }, { name: 'max', value: 90 }] }),
  mathExpression: () => ({ widgets: [{ name: 'expression', value: '560 * 100 // a' }] }),
  imageInfo: () => ({ widgets: [] }),
};

// A new node with `typed` typed into its widgets.
async function place(type, typed) {
  const file = type === 'MaskRectArea' ? './mask-rect-area.js' : './mask-rect-area-advanced.js';
  function NodeType() {}
  await (await extension(file)).beforeRegisterNodeDef(NodeType, { name: type });
  const sources = {};
  const links = {};
  const node = Object.assign(Object.create(NodeType.prototype), {
    properties: {}, size: [270, 356], canvasHeight: 200,
    widgets: Object.keys(typed).map(name => ({ name, value: 0 })),
    inputs: Object.keys(typed).map(name => ({ name, widget: { name }, link: null })),
    graph: { links, getNodeById: id => sources[id] },
    setProperty(name, value) { this.properties[name] = value; },
    addCustomWidget(widget) { this.widgets.push(widget); },
  });
  node.onNodeCreated();
  for (const [name, value] of Object.entries(typed)) {
    const widget = node.widgets.find(w => w.name === name);
    widget.callback.call(widget, value);
  }
  const link = (name, source) => {
    const id = Object.keys(links).length + 1;
    sources[id] = source;
    links[id] = { origin_id: id };
    node.inputs.find(i => i.name === name).link = id;
  };
  const unlink = name => { node.inputs.find(i => i.name === name).link = null; };
  return { node, link, unlink, draw: () => draw(node) };
}

// What the drawing shows: the frame of the picture, the outlined rectangle and the fill of the blur bar as fractions of the frame, and the text.
function draw(node) {
  const calls = [];
  const ctx = { getTransform: () => ({ a: 1, d: 1, e: 0, f: 0 }) };
  for (const name of ['fillRect', 'strokeRect', 'fillText', 'beginPath', 'moveTo', 'lineTo', 'stroke', 'closePath', 'arc', 'fill', 'save', 'restore']) {
    ctx[name] = (...args) => calls.push({ name, args, fillStyle: ctx.fillStyle });
  }
  node.widgets.find(w => w.type === 'customCanvas').draw(ctx, node, node.size[0], 146);
  const [fx, fy, fw, fh] = calls.find(c => c.name === 'fillRect' && c.fillStyle === LiteGraph.WIDGET_BGCOLOR).args;
  const outlined = calls.filter(c => c.name === 'strokeRect').map(({ args: [x, y, w, h] }) => [(x - fx) / fw, (y - fy) / fh, w / fw, h / fh].map(v => +v.toFixed(3)));
  const blur = calls.find(c => c.name === 'fillRect' && c.fillStyle === 'rgba(0, 120, 255, 0.5)').args[2] / fw;
  return { frame: [fx, fy, fw, fh], rects: outlined, blur: +blur.toFixed(3), text: calls.filter(c => c.name === 'fillText').map(c => c.args[0]) };
}

const MASK_RECT_AREA = { x: 0, y: 26, width: 23, height: 74, blur_radius: 0 };
const ADVANCED = { x: 560, y: 150, width: 240, height: 426, image_width: 512, image_height: 512, blur_radius: 0 };

test('Mask Rect Area: x linked to a value computed in the run draws no rectangle and says the preview is unavailable', async () => {
  const unlinked = (await place('MaskRectArea', MASK_RECT_AREA)).draw();
  const { link, draw } = await place('MaskRectArea', MASK_RECT_AREA);
  link('x', SOURCES.mathExpression());

  const shown = draw();

  assert.deepEqual(shown.rects, []);
  assert.deepEqual(shown.text, ['Preview unavailable:', 'x is linked']);
  assert.deepEqual(shown.frame, unlinked.frame);
});

test('Mask Rect Area: x linked to an Int draws the rectangle at the linked value', async () => {
  const { link, draw } = await place('MaskRectArea', MASK_RECT_AREA);
  link('x', SOURCES.int(54));

  assert.deepEqual(draw(), { ...draw(), rects: [[0.54, 0.26, 0.23, 0.74]], text: [] });
});

for (const [source, what] of [['intWithLinkedValue', 'an Int whose value is linked itself'], ['randomInt', 'a node whose first widget is a number but not its output']]) {
  test(`Mask Rect Area: x linked to ${what} draws no rectangle`, async () => {
    const { link, draw } = await place('MaskRectArea', MASK_RECT_AREA);
    link('x', SOURCES[source](54));

    assert.deepEqual(draw(), { ...draw(), rects: [], text: ['Preview unavailable:', 'x is linked'] });
  });
}

test('Mask Rect Area: with the link removed the rectangle comes back from the widgets', async () => {
  const { link, unlink, draw } = await place('MaskRectArea', MASK_RECT_AREA);
  link('x', SOURCES.mathExpression());
  draw();

  unlink('x');

  assert.deepEqual(draw().rects, [[0, 0.26, 0.23, 0.74]]);
  assert.deepEqual(draw().text, []);
});

test('Mask Rect Area: blur_radius linked to a computed value keeps the rectangle and says so in the empty blur bar', async () => {
  const { link, draw } = await place('MaskRectArea', { ...MASK_RECT_AREA, blur_radius: 51 });
  assert.equal(draw().blur, 0.2);
  link('blur_radius', SOURCES.mathExpression());

  assert.deepEqual(draw(), { ...draw(), rects: [[0, 0.26, 0.23, 0.74]], blur: 0, text: ['blur_radius is linked'] });
});

test('Mask Rect Area: x linked to a computed value keeps the blur bar', async () => {
  const { link, draw } = await place('MaskRectArea', { ...MASK_RECT_AREA, blur_radius: 51 });
  link('x', SOURCES.mathExpression());

  assert.deepEqual(draw(), { ...draw(), rects: [], blur: 0.2, text: ['Preview unavailable:', 'x is linked'] });
});

test('Mask Rect Area: blur_radius linked to an Int fills the blur bar to the linked value', async () => {
  const { link, draw } = await place('MaskRectArea', MASK_RECT_AREA);
  link('blur_radius', SOURCES.int(102));
  draw();

  assert.deepEqual(draw(), { ...draw(), rects: [[0, 0.26, 0.23, 0.74]], blur: 0.4, text: [] });
});

test('Mask Rect Area (Advanced): the picture size linked to ImpactImageInfo draws no rectangle and names both inputs', async () => {
  const { link, draw } = await place('MaskRectAreaAdvanced', ADVANCED);
  link('image_width', SOURCES.imageInfo());
  link('image_height', SOURCES.imageInfo());

  const shown = draw();

  assert.deepEqual(shown.rects, []);
  assert.deepEqual(shown.text, ['Preview unavailable:', 'image_width is linked', 'image_height is linked']);
});

test('Mask Rect Area (Advanced): blur_radius linked to a computed value keeps the rectangle and says so in the empty blur bar', async () => {
  const { link, draw } = await place('MaskRectAreaAdvanced', { ...ADVANCED, blur_radius: 51 });
  const rects = draw().rects;
  assert.equal(draw().blur, 0.2);
  link('blur_radius', SOURCES.mathExpression());

  assert.deepEqual(draw(), { ...draw(), rects, blur: 0, text: ['blur_radius is linked'] });
  assert.equal(rects.length, 1);
});

test('Mask Rect Area (Advanced): the picture size linked to Ints scales the frame and the rectangle to it', async () => {
  const { link, draw } = await place('MaskRectAreaAdvanced', ADVANCED);
  link('image_width', SOURCES.int(1024));
  link('image_height', SOURCES.int(576));

  const shown = draw();

  assert.equal(+(shown.frame[2] / shown.frame[3]).toFixed(2), +(1024 / 576).toFixed(2));
  assert.deepEqual(shown.rects, [[+(560 / 1024).toFixed(3), +(150 / 576).toFixed(3), +(240 / 1024).toFixed(3), +(426 / 576).toFixed(3)]]);
  assert.deepEqual(shown.text, []);
});
