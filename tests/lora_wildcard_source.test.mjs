import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

function setup(comfyClass = 'LoraWildcardSource', widget = 'lora_wildcard') {
    const pending = [];
    let extension;
    const app = { registerExtension(value) { extension = value; }, graph: { setDirtyCanvas() {} } };
    const fetch = url => new Promise(resolve => pending.push({ url, resolve }));
    const source = fs.readFileSync(new URL('../js/impact-wildcard.js', import.meta.url), 'utf8')
        .replace(/^import .*;\s*$/gm, '');
    vm.runInNewContext(source, { app, api: { fetchApi: fetch }, fetch, console: { log() {}, error() {} } });
    const category = { name: 'category', value: 'first', callback() {} };
    const wildcard = { name: widget, value: 'A', options: { values: ['A'] } };
    const node = { comfyClass, widgets: [category, wildcard], setDirtyCanvas() {} };
    extension.nodeCreated(node, app);
    async function reply(index, items) {
        pending[index].resolve({ ok: true, json: async () => items });
        await new Promise(setImmediate);
    }
    return { pending, category, wildcard, node, reply, extension, app };
}

test('late creation response cannot replace a restored selection', async () => {
    const { category, wildcard, node, reply } = setup();
    category.value = 'saved';
    wildcard.value = 'Saved second';
    node.onConfigure({});
    await reply(1, ['Saved first', 'Saved second']);
    await reply(0, ['A']);
    assert.equal(category.value, 'saved');
    assert.equal(wildcard.value, 'Saved second');
    assert.deepEqual(Array.from(wildcard.options.values), ['Saved first', 'Saved second']);
});

test('only the latest category response can update the dropdown', async () => {
    const { category, wildcard, reply } = setup();
    await reply(0, ['A']);
    category.value = 'second';
    category.callback('second');
    category.value = 'third';
    category.callback('third');
    await reply(2, ['C']);
    await reply(1, ['B']);
    assert.equal(wildcard.value, 'C');
    assert.deepEqual(Array.from(wildcard.options.values), ['C']);
});

test('returning to a category rejects its older response after a new selection', async () => {
    const { category, wildcard, reply } = setup();
    await reply(0, ['A']);
    for (const value of ['saved', 'other', 'saved']) {
        category.value = value;
        category.callback(value);
    }
    await reply(3, ['Saved first', 'Saved second']);
    wildcard.value = 'Saved second';
    await reply(1, ['Saved first', 'Saved second']);
    await reply(2, ['Other']);
    assert.equal(wildcard.value, 'Saved second');
    assert.deepEqual(Array.from(wildcard.options.values), ['Saved first', 'Saved second']);
});

test('missing saved choices survive restoration for backend validation', async () => {
    const { category, wildcard, node, reply } = setup();
    await reply(0, ['A']);
    category.value = 'saved';
    wildcard.value = 'Removed LoRA';
    node.onConfigure({});
    await reply(1, ['Different LoRA']);
    assert.equal(wildcard.value, 'Removed LoRA');
});

test('category query values are encoded', async () => {
    const { category, pending, reply } = setup();
    await reply(0, ['A']);
    category.value = 'ink & color#1';
    category.callback(category.value);
    assert.equal(new URL(pending[1].url, 'http://localhost').searchParams.get('category'), category.value);
});

test('Text Wildcard Source fills its own dropdown from its own route', async () => {
    const { category, wildcard, pending, reply } = setup('TextWildcardSource', 'text_wildcard');
    assert.equal(pending[0].url, '/impact/get_text_items?category=first');
    await reply(0, ['A']);
    category.value = 'second';
    category.callback('second');
    assert.equal(pending[1].url, '/impact/get_text_items?category=second');
    await reply(1, ['first line', 'second line']);
    assert.equal(wildcard.value, 'first line');
    assert.deepEqual(Array.from(wildcard.options.values), ['first line', 'second line']);
});

test('Lora Wildcard Selector keeps its saved entry and lists the entries of its category', async () => {
    const { category, wildcard, node, pending, reply } = setup('LoraWildcardSelector');
    category.value = 'saved';
    wildcard.value = 'Second';
    node.onConfigure({});
    assert.equal(pending[1].url, '/impact/get_items?category=saved');
    await reply(1, ['First', 'Second', 'Third']);
    assert.equal(wildcard.value, 'Second');
    // The control after generate steps through options.values.
    assert.deepEqual(Array.from(wildcard.options.values), ['First', 'Second', 'Third']);
});

test('refreshing the node definitions restores the entries of the selected category', async () => {
    const { category, wildcard, node, pending, reply } = setup('LoraWildcardSelector');
    await reply(0, ['A']);
    category.value = 'second';
    category.callback('second');
    await reply(1, ['B', 'C']);
    wildcard.value = 'C';
    node.refreshComboInNode({});
    wildcard.options.values = ['A'];  // ComfyUI then applies the list of the first category
    assert.equal(pending[2].url, '/impact/get_items?category=second');
    await reply(2, ['B', 'C']);
    assert.equal(wildcard.value, 'C');
    assert.deepEqual(Array.from(wildcard.options.values), ['B', 'C']);
});

test('existing nodes are not changed or queried', () => {
    const { extension, app, pending } = setup();
    const baseline = JSON.parse(fs.readFileSync(new URL('./workflows/all-impact-nodes.widgets.json', import.meta.url)));
    for (const entry of baseline.nodes.filter(n => !['LoraWildcardSource', 'TextWildcardSource', 'LoraWildcardSelector'].includes(n.type))) {
        const node = { comfyClass: entry.type };
        Object.defineProperty(node, 'widgets', { get() { assert.fail(`Accessed ${entry.type}`); } });
        extension.nodeCreated(node, app);
    }
    assert.equal(pending.length, 1);
});
