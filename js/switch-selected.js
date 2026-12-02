import { api } from "../../scripts/api.js";
import { app } from "../../scripts/app.js";
import { nodeOf } from "./switch-none.js";

export const SWITCHES = ["ImpactSwitch", "LatentSwitch", "SEGSSwitch"];

const takenByLastRun = new Map();

function linkOf(node, name) {
    return node.inputs.find(input => input.name === name)?.link ?? null;
}

function selected(node) {
    if (node.collapsed) return null;
    const link = linkOf(node, "select");
    const fromRun = link != null;
    const run = takenByLastRun.get(node);
    if (fromRun && (!run || run.pending || run.selectLink !== link || run.inputLink !== linkOf(node, `input${run.value}`))) return null;
    const value = fromRun ? run.value : node.widgets.find(widget => widget.name === "select").value;
    const index = node.inputs.findIndex(input => input.name === `input${value}`);
    return index < 0 ? null : { index, fromRun };
}

api.addEventListener("impact-switch-select", ({ detail }) => {
    // A run of another workflow tab reports ids of its own graph, which the open graph may reuse.
    const node = detail.workflow === app.rootGraph.id ? nodeOf(detail.node_id) : null;
    if (!node) return;
    takenByLastRun.set(node, { value: detail.select, selectLink: linkOf(node, "select"), inputLink: linkOf(node, `input${detail.select}`), pending: false });
    node.setDirtyCanvas(true, false);
});
api.addEventListener("execution_start", () => {
    for (const run of takenByLastRun.values()) run.pending = true;
});
api.addEventListener("execution_cached", ({ detail }) => {
    for (const id of detail.nodes) {
        const run = takenByLastRun.get(nodeOf(id));
        if (run) run.pending = false;
    }
});
for (const end of ["execution_success", "execution_error", "execution_interrupted"]) {
    api.addEventListener(end, () => {
        for (const [node, run] of takenByLastRun) {
            if (run.pending) takenByLastRun.delete(node);
        }
        app.canvas.setDirty(true, false);
    });
}

const LOOK = { solid: { bar: 1, tint: 0.12 }, fromRun: { bar: 0.6, tint: 0.08 } };
const BAR_WIDTH = 5, BAR_HEIGHT = 18;
const GAP_TO_LABEL = 6;
const LABEL_INSET = 10;

// Nodes 2.0 draws the node body in the DOM, where the canvas bar does not show, and a typed value does not draw the canvas again.
const marks = document.createElement("style");
document.head.append(marks);

function markRows() {
    requestAnimationFrame(markRows);
    const rules = app.canvas.graph.nodes.filter(node => SWITCHES.includes(node.type)).flatMap(node => {
        const mark = selected(node);
        if (!mark) return [];
        const look = mark.fromRun ? LOOK.fromRun : LOOK.solid;
        const row = `.lg-slot--input:has([data-slot-key="${node.id}-in-${mark.index}"])`;
        return [`${row} { position: relative; border-radius: 4px; background: color-mix(in srgb, var(--fg-color) ${look.tint * 100}%, transparent); }`,
            `${row}::after { content: ""; position: absolute; left: calc(100% - 2px); top: calc(50% - ${BAR_HEIGHT / 2}px); width: ${BAR_WIDTH}px; height: ${BAR_HEIGHT}px; border-radius: ${BAR_WIDTH / 2}px; `
            + `background: var(--fg-color); opacity: ${look.bar}; pointer-events: none; }`];
    }).join("\n");
    if (marks.textContent !== rules) marks.textContent = rules;
}

app.registerExtension({
    name: "Comfy.Impact.SwitchSelected",
    setup: markRows,
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (!SWITCHES.includes(nodeData.name)) return;
        const onDrawForeground = nodeType.prototype.onDrawForeground;
        nodeType.prototype.onDrawForeground = function (ctx) {
            onDrawForeground?.apply(this, arguments);
            const mark = selected(this);
            // Zoomed out, the canvas draws no labels, and a mark placed by them would float in the node.
            if (!mark || app.canvas.low_quality) return;
            const look = mark.fromRun ? LOOK.fromRun : LOOK.solid;
            const [x, y] = this.getInputPos(mark.index);
            const top = y - this.pos[1] - BAR_HEIGHT / 2;
            ctx.save();
            ctx.font = app.canvas.inner_text_font;
            const label = slot => ctx.measureText(slot.label || slot.localized_name || slot.name).width;
            const longest = Math.max(...this.inputs.filter(input => /^input\d+$/.test(input.name)).map(label));
            const output = this.outputs.findIndex((_, index) => Math.abs(this.getOutputPos(index)[1] - y) < 1);
            const outputLabel = output < 0 ? Infinity : this.getOutputPos(output)[0] - this.pos[0] - LABEL_INSET - label(this.outputs[output]);
            const column = Math.min(x - this.pos[0] + LABEL_INSET + longest + GAP_TO_LABEL, outputLabel - GAP_TO_LABEL - BAR_WIDTH);
            ctx.fillStyle = LiteGraph.NODE_SELECTED_TITLE_COLOR;
            ctx.globalAlpha = look.tint;
            ctx.beginPath();
            ctx.roundRect(4, top, column + 1, BAR_HEIGHT, 4);
            ctx.fill();
            ctx.globalAlpha = look.bar;
            ctx.beginPath();
            ctx.roundRect(column, top, BAR_WIDTH, BAR_HEIGHT, BAR_WIDTH / 2);
            ctx.fill();
            ctx.restore();
        };
    }
});
