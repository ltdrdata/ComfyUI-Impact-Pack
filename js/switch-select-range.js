import { app } from "../../scripts/app.js";
import { SWITCHES } from "./switch-selected.js";

const INT = "ImpactInt";
const shownOnAFrame = new WeakSet();
let rangeOfTheNodeDef;

function rangeOf(node) {
    const selects = (node.outputs[0].links ?? []).map(id => node.graph.getLink(id)).flatMap(link => {
        const sw = node.graph.getNodeById(link?.target_id);
        return SWITCHES[sw?.type] && sw.inputs[link.target_slot].name === "select" ? [sw.widgets.find(widget => widget.name === "select").options] : [];
    });
    const min = Math.max(rangeOfTheNodeDef.min, ...selects.map(select => select.min));
    return { min, max: Math.max(min, Math.min(rangeOfTheNodeDef.max, ...selects.map(select => select.max))) };
}

function fit(node) {
    const value = node.widgets.find(widget => widget.name === "value");
    const { min, max } = rangeOf(node);
    if (value.options.min === min && value.options.max === max) return;
    // Nodes 2.0 reads a range again only from another options object.
    value.options = { ...value.options, min, max };
    if (shownOnAFrame.has(node)) value.value = Math.min(Math.max(value.value, min), max);
}

function fitEveryFrame() {
    requestAnimationFrame(fitEveryFrame);
    for (const node of app.canvas.graph.nodes) {
        if (node.type !== INT) continue;
        fit(node);
        shownOnAFrame.add(node);
    }
}

app.registerExtension({
    name: "Comfy.Impact.SwitchSelectRange",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== INT) return;
        rangeOfTheNodeDef = nodeData.input.required.value[1];
        const onConnectionsChange = nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange = function () {
            onConnectionsChange?.apply(this, arguments);
            // In the step that links it by hand, so that one undo takes the link and the value back.
            fit(this);
        };
    },
    setup: fitEveryFrame,
});
