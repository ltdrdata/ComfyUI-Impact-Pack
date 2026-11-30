import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const source = readFileSync(new URL('../js/impact-sam-editor.js', import.meta.url), 'utf8');

async function loadSam(legacyUI = false, ui = { ComfyDialog: class {}, $el: () => {} }) {
  const window = new EventTarget();
  Object.assign(window, { innerWidth: 1600, innerHeight: 1000 });
  if (!legacyUI) window.comfyAPI = { ui };
  const registered = [];
  const context = vm.createContext({
    window, Event, URL, URLSearchParams,
    Image: class {
      set src(value) {
        this.url = String(value);
        [this.width, this.height] = this.url.includes('portrait') ? [700, 1300] : [1400, 800];
      }
      get src() { return this.url; }
    },
  });
  const ComfyApp = {};
  const toasts = [];
  const app = { registerExtension: extension => registered.push(extension), extensionManager: { toast: { add: toast => toasts.push(toast) } } };
  const api = { fetchApi: async () => ({ ok: true }) };
  const imports = {
    '../../scripts/app.js': { app, ComfyApp },
    '../../scripts/api.js': { api },
    '../../scripts/ui.js': ui,
  };
  const requests = [];
  async function load(specifier) {
    requests.push(specifier);
    if (specifier === './image-path.js') {
      const shipped = new vm.SourceTextModule(readFileSync(new URL('../js/image-path.js', import.meta.url), 'utf8'), { context });
      await shipped.link(load);
      await shipped.evaluate();
      return shipped;
    }
    assert.ok(imports[specifier], `Unexpected import: ${specifier}`);
    const values = imports[specifier];
    const module = new vm.SyntheticModule(Object.keys(values), function () {
      for (const [key, value] of Object.entries(values)) this.setExport(key, value);
    }, { context });
    await module.link(load);
    await module.evaluate();
    return module;
  }
  const module = new vm.SourceTextModule(`${source}\nexport { ImpactSamEditorDialog, uploadMask };`, {
    context, importModuleDynamically: load,
  });
  await module.link(load);
  await module.evaluate();
  assert.deepEqual(registered.map(extension => extension.name), ['Comfy.Impact.SAMEditor']);
  assert.equal(requests.includes('../../scripts/ui.js'), legacyUI);
  return { module, window, ComfyApp, app, api, registered, toasts };
}

for (const legacyUI of [false, true]) {
  test(`resize redraws only the current image (${legacyUI ? 'UI module fallback' : 'global UI exports'})`, async () => {
    const { module, window } = await loadSam(legacyUI);
    const draws = [];
    const imageCanvas = {
      width: 0, height: 0, offsetTop: 0, offsetLeft: 0,
      get clientWidth() { return this.width; },
      getContext: () => ({ drawImage: image => draws.push(image.src) }),
    };
    const dialog = Object.create(module.namespace.ImpactSamEditorDialog.prototype);
    Object.assign(dialog, {
      maskCanvas: { style: {} }, maskCtx: {},
      pointsCanvas: { style: {} }, pointsCtx: { canvas: {} },
      prompt_points: [], saveButton: {},
    });
    for (const name of ['landscape', 'portrait']) {
      dialog.setImages(`http://localhost/${name}.png`, imageCanvas, dialog.pointsCanvas);
      dialog.image.onload();
    }
    draws.length = 0;
    window.innerWidth = 1100;
    window.dispatchEvent(new Event('resize'));
    assert.equal(draws.length, 1, 'Resize redrew images from previous editing sessions');
    assert.match(draws[0], /portrait\.png/);
  });
}

test('upload creates missing image metadata for core preview refresh', async () => {
  const { module, ComfyApp } = await loadSam();
  ComfyApp.clipspace = { selectedIndex: 0, imgs: [{ src: 'http://localhost/original.png' }] };
  let refreshes = 0;
  ComfyApp.clipspace_invalidate_handler = () => { refreshes++; };
  const saved = { filename: 'saved.png', subfolder: '', type: 'temp' };
  await module.namespace.uploadMask(saved, {});
  assert.deepEqual(ComfyApp.clipspace.images?.[0], saved,
    'Saved image metadata is required when the core refreshes node previews');
  assert.equal(refreshes, 1);
});

test('Open in SAM Detector explains a node that shows no image and opens one that does', async () => {
  const { module, ComfyApp, app, registered, toasts } = await loadSam();
  const copied = [];
  ComfyApp.copyToClipspace = node => copied.push(node);
  let shown = 0;
  module.namespace.ImpactSamEditorDialog.getInstance = () => ({ show: () => { shown++; } });
  class NodeType { getExtraMenuOptions() {} }
  await registered[0].beforeRegisterNodeDef(NodeType, { output: ['IMAGE', 'MASK'] }, app);
  const open = node => {
    const options = [];
    node.getExtraMenuOptions(null, options);
    assert.equal(options[0].content, 'Open in SAM Detector');
    options[0].callback();
  };

  for (const imgs of [undefined, [{ src: '' }], [{ src: 'http://localhost/view?filename=gone.png', complete: true, naturalWidth: 0 }]]) {
    open(Object.assign(new NodeType(), { imgs }));
  }
  assert.equal(toasts.length, 3);
  assert.match(toasts[0].detail, /after the node itself has been executed/);
  assert.deepEqual([copied.length, shown], [0, 0]);

  const node = Object.assign(new NodeType(), { imgs: [{ src: 'http://localhost/view?filename=a.png', complete: true, naturalWidth: 256 }] });
  open(node);
  assert.equal(toasts.length, 3);
  assert.deepEqual([copied, shown, ComfyApp.clipspace_return_node], [[node], 1, node]);
});

test('Detect that gets no mask from the server says so and keeps the mask shown', async () => {
  const { module, api, toasts } = await loadSam();
  api.fetchApi = async () => ({ ok: false, status: 400 });
  const drawn = [];
  const shown = { src: 'blob:earlier-mask' };
  const dialog = Object.create(module.namespace.ImpactSamEditorDialog.prototype);
  Object.assign(dialog, {
    prepared: true, prompt_points: [[true, 10, 10]], confidence: 70, mask_image: shown,
    maskCtx: { canvas: {}, clearRect: () => drawn.push('clear'), drawImage: () => drawn.push('draw') },
  });
  await dialog.detect_and_invalidate_mask_canvas(dialog);
  assert.equal(toasts.length, 1);
  assert.match(toasts[0].detail, /server log/);
  assert.deepEqual(drawn, []);
  assert.equal(dialog.mask_image, shown);
});

test('Open in SAM Detector with a model the server cannot load shows the guide in place of the editor', async () => {
  const guides = [];
  class ComfyDialog {
    constructor() { this.element = { style: {} }; }
    show(content) { guides.push(content); }
  }
  const $el = (tag, props = {}, children = []) => Array.isArray(props) ? { tag, children: props } : { tag, ...props, children };
  const { module, api, app, ComfyApp } = await loadSam(false, { ComfyDialog, $el });
  const settings = { 'Impact.SAMDetector.Kind': 'sam3', 'Impact.SAMDetector.Model': '(none)', 'Impact.SAMDetector.Device': 'ini' };
  app.extensionManager.setting = { get: id => settings[id] };
  const posted = [];
  api.fetchApi = async (path, options) => {
    if (path === '/impact/sam/models')
      return { ok: true, json: async () => ({ models: { sam: ['sam_vit_b_01ec64.pth'], sam2: [], sam3: [] }, ini: { model: 'sam_vit_b_01ec64.pth', cpu: false } }) };
    posted.push(JSON.parse(options.body));
    return { ok: false, status: 400, json: async () => ({
      kind: 'sam3', missing: ['no_model_of_kind'], links: [['sam3.1_multiplex_fp16.safetensors', 'https://example.invalid/sam3']],
      command: 'hf download sam3', folders: ['/models/sams', '/models/checkpoints'] }) };
  };
  const node = {};
  ComfyApp.clipspace = { selectedIndex: 0, imgs: [{ src: 'http://localhost/view?filename=a.png&type=input&subfolder=' }] };
  ComfyApp.clipspace_return_node = node;
  ComfyApp.onClipspaceEditorClosed = () => { ComfyApp.clipspace_return_node = null; };
  const editor = Object.create(module.namespace.ImpactSamEditorDialog.prototype);
  editor.element = { style: {}, appendChild: () => assert.fail('the editor opened') };

  await editor.show();

  assert.deepEqual(posted, [{ sam_model_name: '(none)', sam_kind: 'sam3', filename: 'a.png', type: 'input', subfolder: '' }]);
  assert.equal(editor.element.style.display, undefined);
  assert.equal(ComfyApp.clipspace_return_node, null, 'the node menus would keep hiding Copy (Clipspace)');
  const shown = JSON.stringify(guides);
  for (const text of ['There is no SAM3 model in the model folders.', 'https://example.invalid/sam3', 'hf download sam3', '/models/checkpoints'])
    assert.ok(shown.includes(text), text);
});

async function loadSamWithDialogs() {
  const dialogs = [];
  class ComfyDialog {
    constructor(tag, buttons) { this.element = { style: {} }; this.buttons = buttons; this.closed = false; dialogs.push(this); }
    show(content) { this.content = content; this.closed = false; }
    close() { this.closed = true; }
  }
  const $el = (tag, props = {}, children = []) => Array.isArray(props) ? { tag, children: props } : { tag, ...props, children };
  const loaded = await loadSam(false, { ComfyDialog, $el });
  loaded.app.extensionManager.setting = { get: id => ({ 'Impact.SAMDetector.Kind': 'ini', 'Impact.SAMDetector.Device': 'ini' })[id] };
  return { ...loaded, dialogs };
}

// a server that runs a workflow: /sam/prepare answers 409 until the request accepts it
function runningServer(posted) {
  return async (path, options) => {
    if (path === '/impact/sam/models')
      return { ok: true, json: async () => ({ models: { sam: [], sam2: [], sam3: [] }, ini: { model: 'sam_vit_b_01ec64.pth', cpu: false } }) };
    const body = JSON.parse(options.body);
    posted.push([path, body]);
    if (path === '/sam/prepare')
      return body.accept_running_workflow ? { ok: true, status: 200 } : { ok: false, status: 409, json: async () => ({ reason: 'workflow_running' }) };
    return { ok: false, status: 400 };
  };
}

async function answerWarning(dialogs, button) {
  for (let i = 0; i < 50 && !dialogs.some(d => d.content && !d.closed); i++)
    await new Promise(resolve => setImmediate(resolve));
  const warning = dialogs.find(d => d.content && !d.closed);
  assert.equal(warning.content.textContent, "A workflow is running. The SAM Detector has to load its SAM model, which uses memory beside the running workflow and may slow it down or make it fail. Load the SAM model now? If you don't, Detect asks again.");
  warning.buttons.find(b => b.textContent === button).onclick();
}

for (const [button, expected] of [['Load the model', 'ready'], ["Don't load now", 'declined']]) {
  test(`Opening the SAM Detector while a workflow runs asks first, and ${button} ${expected === 'declined' ? 'loads nothing' : 'loads the model'}`, async () => {
    const { module, api, dialogs } = await loadSamWithDialogs();
    const posted = [];
    api.fetchApi = runningServer(posted);
    const editor = Object.create(module.namespace.ImpactSamEditorDialog.prototype);

    const prepared = editor.load_sam('http://localhost/view?filename=a.png&type=input&subfolder=');
    await answerWarning(dialogs, button);

    assert.equal(await prepared, expected);
    const sent = { sam_model_name: 'auto', filename: 'a.png', type: 'input', subfolder: '' };
    assert.deepEqual(posted, expected === 'declined' ? [['/sam/prepare', sent]] : [['/sam/prepare', sent], ['/sam/prepare', { ...sent, accept_running_workflow: true }]]);
  });
}

test("Detect after Don't load now asks again before it loads the model and detects", async () => {
  const { module, api, toasts, dialogs } = await loadSamWithDialogs();
  const posted = [];
  api.fetchApi = runningServer(posted);
  const editor = Object.create(module.namespace.ImpactSamEditorDialog.prototype);
  Object.assign(editor, { prepared: false, prompt_points: [[true, 10, 10]], confidence: 70,
    prepare_data: { sam_model_name: 'auto', filename: 'a.png', type: 'input', subfolder: '' } });

  const declined = editor.detect(editor);
  await answerWarning(dialogs, "Don't load now");
  assert.equal(await declined, null);
  assert.deepEqual(posted.map(([path]) => path), ['/sam/prepare']);

  const accepted = editor.detect(editor);
  await answerWarning(dialogs, 'Load the model');
  await accepted;
  assert.deepEqual(posted.map(([path, body]) => [path, body.accept_running_workflow ?? false]),
    [['/sam/prepare', false], ['/sam/prepare', false], ['/sam/prepare', true], ['/sam/detect', false]]);
  assert.equal(editor.prepared, true);
  assert.equal(toasts.length, 1, 'the stand-in server finds no mask');
});
