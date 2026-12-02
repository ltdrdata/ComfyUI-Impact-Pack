import { app } from "../../scripts/app.js";
import { SWITCHES } from "./switch-selected.js";

const PICK = "impact-select-in-switches";
const ICON = "impact-switch-pick-icon";

const selector = `url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round'%3E%3Cpath d='M2 6h3M2 18h3M19 12h3M8 6.8l8.1 4.5'/%3E%3Ccircle cx='6.5' cy='6' r='1.5'/%3E%3Ccircle cx='6.5' cy='18' r='1.5'/%3E%3Ccircle cx='17.5' cy='12' r='1.5'/%3E%3C/svg%3E") center / contain no-repeat`;
const looks = document.createElement("style");
looks.textContent = `.${ICON} { display: inline-block; width: 16px; height: 16px; background: currentColor; -webkit-mask: ${selector}; mask: ${selector}; }`;

let lastPress = null;

const selectOf = sw => sw.widgets.find(widget => widget.name === "select");
const isSelected = ({ sw, number }) => selectOf(sw).value === number;

function switchInputsOf(node) {
    return (node.outputs ?? []).flatMap(output => (output.links ?? []).flatMap(id => {
        const link = node.graph.getLink(id);
        const sw = node.graph.getNodeById(link?.target_id);
        const number = SWITCHES.includes(sw?.type) && /^input(\d+)$/.exec(sw.inputs[link.target_slot].name)?.[1];
        if (!number || sw.inputs.some(input => input.name === "select" && input.link != null)) return [];
        return [{ sw, number: Number(number) }];
    }));
}

function pick(links) {
    app.canvas.emitBeforeChange();
    for (const { sw, number } of links.filter(link => !isSelected(link))) {
        const select = selectOf(sw);
        select.value = number;
        select.callback?.(number);
    }
    app.canvas.emitAfterChange();
    app.canvas.setDirty(true, true);
}

function pickForSelectedNodes() {
    const nodes = Object.values(app.canvas.selected_nodes).filter(node => switchInputsOf(node).length);
    const links = nodes.flatMap(switchInputsOf);
    if (links.length < 2) return pick(links);

    const sharesTitle = sw => links.some(link => link.sw !== sw && link.sw.title === sw.title);
    const rows = links.map(link => ({
        content: `${link.sw.title}${sharesTitle(link.sw) ? ` #${link.sw.id}` : ""}: input${link.number}`,
        disabled: isSelected(link),
        links: [link],
    }));
    new LiteGraph.ContextMenu([{ content: "All", disabled: links.every(isSelected), links }, null, ...rows],
        { title: "Select in", event: lastPress, callback: row => pick(row.links) });
}

app.registerExtension({
    name: "Comfy.Impact.SwitchPick",
    setup() {
        document.head.append(looks);
        document.addEventListener("pointerdown", event => { lastPress = event; }, true);
    },
    commands: [{ id: PICK, label: "Impact: Select in the linked switches", icon: ICON, function: pickForSelectedNodes }],
    getSelectionToolboxCommands: item => switchInputsOf(item).length ? [PICK] : [],
});
