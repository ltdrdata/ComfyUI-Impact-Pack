import { api } from "../../scripts/api.js";
import { app } from "../../scripts/app.js";

// The server keeps the result of a node under what went into it: the type and the values of the node, and the same of every node before it.
// A later prompt with the same takes that result from the cache, and the node does not run and tells nothing.
// So what a node told when it made its result is kept here under the same, as { texts, select }. The server drops old results; here the oldest go first.
const told = new Map();
const KEPT = 1000;

// cyrb53, a hash of 53 bits: what went into a node can be the whole graph before it.
function hashOf(text) {
    let low = 0xdeadbeef, high = 0x41c6ce57;
    for (let index = 0; index < text.length; index++) {
        const code = text.charCodeAt(index);
        low = Math.imul(low ^ code, 2654435761);
        high = Math.imul(high ^ code, 1597334677);
    }
    low = Math.imul(low ^ (low >>> 16), 2246822507) ^ Math.imul(high ^ (high >>> 13), 3266489909);
    high = Math.imul(high ^ (high >>> 16), 2246822507) ^ Math.imul(low ^ (low >>> 13), 3266489909);
    return 4294967296 * (2097151 & high) + (low >>> 0);
}

// [node id, output slot], as ComfyUI tells a link from a value.
const isLink = value => Array.isArray(value) && value.length === 2 && typeof value[0] === "string" && typeof value[1] === "number";

function signatureOf(prompt, id) {
    const { output, signatures } = prompt;
    if (!output?.[id]) return undefined;
    if (!signatures.has(id)) {
        const { class_type, inputs } = output[id];
        const went = Object.keys(inputs).sort().map(name => [name, isLink(inputs[name]) ? [signatureOf(prompt, inputs[name][0]), inputs[name][1]] : inputs[name]]);
        signatures.set(id, hashOf(JSON.stringify([class_type, went])));
    }
    return signatures.get(id);
}

const toldBy = (prompt, id) => told.get(signatureOf(prompt, id));

// Nothing is kept of a node of a prompt that the server does not know.
function noteOf(prompt, id) {
    const signature = signatureOf(prompt, id);
    if (signature === undefined) return undefined;
    if (!told.has(signature)) {
        if (told.size >= KEPT) told.delete(told.keys().next().value);
        told.set(signature, { texts: new Set() });
    }
    return told.get(signature);
}

// What went into a node is what the server ran, and that is not always what the page queued: a handler of a pack changes a prompt on its way in, as this pack
// fills in a wildcard and takes from a Switch what is not selected. So the page asks the server of each prompt, once, when its first message arrives:
// its graph and its workflow. `seen` are its nodes that the page saw run or come from the cache, and `signatures` those of its nodes that were asked for.
const prompts = new Map();
async function asTheServerRanIt(prompt_id) {
    const answer = await api.fetchApi(`/impact/prompt/${encodeURIComponent(prompt_id)}`);
    return { ...(answer.ok && await answer.json()), seen: new Set(), signatures: new Map() };
}
function promptOf(prompt_id) {
    if (!prompts.has(prompt_id)) prompts.set(prompt_id, asTheServerRanIt(prompt_id));
    return prompts.get(prompt_id);
}

// The server tells how many prompts wait or run. With none left the page lets go of what it knows of prompts: of one without a client it is not told the end.
api.addEventListener("status", ({ detail }) => {
    if (detail?.exec_info?.queue_remaining === 0) prompts.clear();
});

let marks = [];
let layer;
const frames = document.createElement("style");
const looks = document.createElement("style");
looks.textContent = `
    .impact-none-layer { position: absolute; inset: 0; overflow: hidden; pointer-events: none; z-index: 10; }
    .impact-none-bubble { position: absolute; display: flex; align-items: center; gap: 8px; padding: 6px 7px 6px 12px; border-radius: 12px;
        background: #f5a623; color: #000; font: 600 13px sans-serif; white-space: pre; pointer-events: auto; }
    .impact-none-bubble::after { content: ""; position: absolute; left: 18px; top: 100%; border: 10px solid transparent; border-bottom-width: 0; border-top-color: #f5a623; }
    .impact-none-bubble button { width: 18px; height: 18px; border: 0; border-radius: 50%; padding: 0; cursor: pointer; background: #0002 center / 10px no-repeat
        url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 10 10'%3E%3Cpath d='M1.5 1.5l7 7m0-7l-7 7' stroke='%23000' stroke-width='1.6' stroke-linecap='round'/%3E%3C/svg%3E"); }
    .impact-none-bubble button:hover { background-color: #0005; }`;
document.head.append(looks, frames);

const drawnAs = node => `.lg-node[data-node-id="${node.id}"]`;

function cornerOf(node) {
    if (node?.graph !== app.canvas.graph) return null;
    const element = document.querySelector(drawnAs(node));
    if (element || LiteGraph.vueNodesMode) return element?.getBoundingClientRect();
    const [left, top] = app.canvasPosToClientPos(node.getBounding());
    return { left, top };
}

function outline() {
    return marks.some(({ node }) => node === this) ? { color: "#f5a623", lineWidth: 3, padding: 4.5 } : undefined;
}

function drawOutline(node) {
    if (!node) return;
    node.strokeStyles.impactMark = outline;
    node.setDirtyCanvas(true);
}

function place() {
    const area = layer.getBoundingClientRect();
    const framed = [];
    const shown = shownWorkflow();
    for (const mark of marks) {
        const node = mark.workflow === shown ? nodeOf(mark.id) : undefined;
        if (node !== mark.node) drawOutline(mark.node = node);
        const { bubble } = mark;
        const corner = cornerOf(node);
        bubble.hidden = !corner;
        if (!corner) continue;
        bubble.style.left = `${corner.left - area.left}px`;
        bubble.style.bottom = `${area.bottom - corner.top + 14}px`;
        framed.push(`${drawnAs(node)} { outline: 3px solid #f5a623; outline-offset: 3px; }`);
    }
    if (frames.textContent !== framed.join("")) frames.textContent = framed.join("");
}

let following = false;
function follow() {
    place();
    following = marks.length > 0;
    if (following) requestAnimationFrame(follow);
}

function unmark(gone) {
    for (const { bubble } of gone) bubble.remove();
    marks = marks.filter(mark => !gone.includes(mark));
    for (const { node } of gone) drawOutline(node);
    place();
}

function mark(workflow, id, text) {
    let made = marks.find(mark => mark.workflow === workflow && mark.id === id);
    if (!made) {
        const bubble = document.createElement("div");
        bubble.className = "impact-none-bubble";
        const close = document.createElement("button");
        close.title = close.ariaLabel = "Remove this mark";
        made = { workflow, id, bubble, close, texts: new Set() };
        close.addEventListener("click", () => unmark([made]));
        layer.append(bubble);
        marks.push(made);
    }
    made.texts.add(text);
    made.bubble.textContent = [...made.texts].join("\n");
    made.bubble.append(made.close);
}

const rootGraph = () => app.rootGraph ?? app.graph;
const shownWorkflow = () => rootGraph().id;

export function nodeOf(executionId) {
    let graph = rootGraph();
    let node;
    for (const id of String(executionId).split(":")) {
        node = graph?.getNodeById(id);
        graph = node?.subgraph;
    }
    return node;
}

// The messages are handled in the order in which they arrive, each when the server has told of its prompt.
let handled = Promise.resolve();
function onEventOfAPrompt(name, handle) {
    api.addEventListener(name, ({ detail }) => {
        const prompt = promptOf(detail.prompt_id);
        const turn = async () => handle(detail, await prompt);
        return handled = handled.then(turn, turn);
    });
}

app.registerExtension({
    name: "Comfy.Impact.SwitchNone",
    setup() {
        layer = document.createElement("div");
        layer.className = "impact-none-layer";
        app.canvas.canvas.parentElement.append(layer);
    }
});

onEventOfAPrompt("execution_start", (detail, prompt) => unmark(marks.filter(mark => mark.workflow === prompt.workflow)));

function warn(prompt, id, texts) {
    for (const text of texts) mark(prompt.workflow, id, text);
    if (!following) follow();
}

const warnAsKept = (prompt, id) => warn(prompt, id, toldBy(prompt, id)?.texts ?? []);

// The message has every node of the prompt that is no longer pending, and comes again with each step of a node. A node that runs makes its result anew, so what was
// kept of the result before goes. A node that is finished without having run was taken from the cache after the start of the prompt: another prompt in flight,
// or an equal node of this one, made its result meanwhile.
onEventOfAPrompt("progress_state", (detail, prompt) => {
    for (const [id, { state }] of Object.entries(detail.nodes)) {
        if (prompt.seen.has(id)) continue;
        prompt.seen.add(id);
        if (state === "finished") warnAsKept(prompt, id);
        else told.delete(signatureOf(prompt, id));
    }
});
onEventOfAPrompt("execution_cached", (detail, prompt) => {
    for (const id of detail.nodes) {
        prompt.seen.add(id);
        warnAsKept(prompt, id);
    }
});
onEventOfAPrompt("impact-switch-none", (detail, prompt) => {
    const note = noteOf(prompt, detail.node_id);
    if (note) note.select = detail.select;
});
onEventOfAPrompt("impact-node-warning", (detail, prompt) => {
    const texts = noteOf(prompt, detail.node_id)?.texts;
    // A node that runs for each item of a list warns for each of them, also after the x took its mark away.
    if (texts?.has(detail.text)) return;
    texts?.add(detail.text);
    warn(prompt, detail.node_id, [detail.text]);
});

onEventOfAPrompt("execution_error", (detail, prompt) => {
    const { output } = prompt;
    const empty = Object.entries(detail.current_inputs ?? {}).filter(([, values]) => values?.length === 1 && values[0] === null).map(([name]) => name);
    if (!output || !empty.length) return;
    for (const name of empty) {
        const source = output[detail.node_id]?.inputs?.[name];
        if (!isLink(source) || !["ImpactSwitch", "LatentSwitch", "SEGSSwitch"].includes(output[source[0]]?.class_type)) continue;
        const inputs = output[source[0]].inputs;
        const select = Number.isInteger(inputs.select) ? inputs.select : toldBy(prompt, source[0])?.select;
        if (select === undefined) continue;
        const given = inputs[`input${select}`];
        const found = isLink(given)
            ? [[source[0], `passed on the None of input${select}`], [given[0], "gave None to the Switch (Any)"]]
            : [[source[0], `returned None: select is ${select}, input${select} has no link`]];
        for (const [id, text] of found) mark(prompt.workflow, id, text);
    }
    if (!following) follow();
});

// A prompt has ended. ComfyUI also tells of a node that was blocked with a message as an error, and goes on with the prompt.
for (const end of ["execution_success", "execution_interrupted", "execution_error"]) {
    onEventOfAPrompt(end, detail => {
        if (detail.exception_type !== "ExecutionBlocked") prompts.delete(detail.prompt_id);
    });
}
