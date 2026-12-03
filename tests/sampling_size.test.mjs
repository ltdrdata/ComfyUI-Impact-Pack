import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const source = readFileSync(new URL('../js/sampling-size.js', import.meta.url), 'utf8');
const SELECT = 'Select a preset to fill in the resolutions';

async function create(comfyClass) {
  let extension;
  const app = { registerExtension(registered) { extension = registered; } };
  const context = vm.createContext({});
  const module = new vm.SourceTextModule(source, { context });
  await module.link(() => new vm.SyntheticModule(['app'], function () { this.setExport('app', app); }, { context }));
  await module.evaluate();

  const node = {
    comfyClass,
    widgets: [{ name: 'resolutions', value: '1024x1024' }],
    addWidget(type, name, value, callback, options) {
      const widget = { type, name, value, callback, options };
      this.widgets.push(widget);
      return widget;
    },
  };
  extension.nodeCreated(node);
  const pick = value => { node.widgets[1].value = value; node.widgets[1].callback(value); };
  return { node, pick };
}

test('a preset fills in its resolutions and the combo goes back to its label', async () => {
  const { node, pick } = await create('SamplingSizeDetailerHookProvider');
  const [resolutions, preset] = node.widgets;

  assert.deepEqual([preset.type, preset.name, preset.value], ['combo', 'preset', SELECT]);
  assert.deepEqual([...preset.options.values], [SELECT, 'SD1.5', 'SDXL', 'FLUX Kontext', 'Qwen-Image', 'Z-Image', 'HiDream-I1',
    'CoreML 512x512', 'CoreML 512x768', 'CoreML 768x512', 'CoreML 768x768']);
  assert.equal(preset.options.serialize, false);

  pick('SD1.5');
  assert.equal(resolutions.value, '512x512\n512x640\n640x512\n512x768\n768x512');
  assert.equal(preset.value, SELECT);

  pick('SDXL');
  assert.equal(resolutions.value, '1024x1024\n1152x896\n896x1152\n1216x832\n832x1216\n1344x768\n768x1344\n1536x640\n640x1536');
  assert.equal(preset.value, SELECT);
});

test('a Core ML preset fills in the one size of its model', async () => {
  const { node, pick } = await create('SamplingSizeDetailerHookProvider');

  pick('CoreML 512x768');

  assert.equal(node.widgets[0].value, '512x768');
});

test('every preset is a list the node reads, square first and no size twice', async () => {
  const { node, pick } = await create('SamplingSizeDetailerHookProvider');

  for (const name of node.widgets[1].options.values.slice(1)) {
    pick(name);
    const sizes = node.widgets[0].value.split('\n');
    assert.ok(sizes.every(size => /^[1-9]\d*x[1-9]\d*$/.test(size)), name);
    assert.equal(new Set(sizes).size, sizes.length, name);
    if (!name.startsWith('CoreML')) assert.equal(sizes[0].split('x')[0], sizes[0].split('x')[1], name);
  }
});

test('the label itself leaves the resolutions as they are', async () => {
  const { node, pick } = await create('SamplingSizeDetailerHookProvider');

  node.widgets[0].value = '768x768';
  pick(SELECT);

  assert.equal(node.widgets[0].value, '768x768');
});

test('other nodes get no preset widget', async () => {
  const { node } = await create('CropRegionMultipleDetailerHookProvider');

  assert.equal(node.widgets.length, 1);
});
