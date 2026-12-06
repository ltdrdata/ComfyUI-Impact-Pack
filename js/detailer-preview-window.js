import { api } from "../../scripts/api.js";
import { app } from "../../scripts/app.js";

const DETAILERS = new Set(["DetailerForEach", "DetailerForEachAutoRetry", "DetailerForEachDebug", "DetailerForEachPipe", "DetailerForEachDebugPipe",
    "DetailerForEachPipeForAnimateDiff", "FaceDetailer", "FaceDetailerPipe", "MaskDetailerPipe", "SEGSDetailer", "SEGSDetailerForAnimateDiff"]);
const PREVIEW_WINDOW = "impact_preview_window";
const DISPLAY_ID_OF_NO_NODE = "impact_preview_window";
const COMMAND = "impact-preview-in-window";
const windows = new Map();

const looks = document.createElement("style");
looks.textContent = `
    .impact-preview-window { position: fixed; z-index: 1000; display: flex; flex-direction: column; min-width: 120px; min-height: 120px; resize: both; overflow: hidden;
        background: var(--comfy-menu-bg); color: var(--fg-color); border: 1px solid var(--border-color); border-radius: 6px; box-shadow: 0 4px 16px #0008; font: 12px sans-serif; }
    .impact-preview-window.selected { z-index: 1001; outline: 2px solid var(--fg-color); }
    .impact-preview-window header { display: flex; align-items: center; gap: 8px; padding: 4px 8px; cursor: move; user-select: none; background: var(--comfy-input-bg); }
    .impact-preview-window header span:first-child { flex: 1; overflow: hidden; white-space: nowrap; text-overflow: ellipsis; }
    .impact-preview-window header button { border: 0; padding: 0 2px; background: none; color: inherit; cursor: pointer; font-size: 14px; }
    .impact-preview-window img { flex: 1; min-height: 0; width: 100%; object-fit: contain; }`;
document.head.append(looks);

function open(node) {
    const place = node.properties[PREVIEW_WINDOW];
    const box = document.createElement("div");
    box.className = "impact-preview-window";
    box.innerHTML = "<header><span></span><span></span><button>✕</button></header><img>";
    box.style.left = `${Math.max(0, Math.min(place.x, window.innerWidth - 120))}px`;
    box.style.top = `${Math.max(0, Math.min(place.y, window.innerHeight - 40))}px`;
    box.style.width = `${place.w}px`;
    box.style.height = `${place.h}px`;
    const [title, size, close] = box.querySelector("header").children;
    const picture = box.querySelector("img");
    title.textContent = `${node.title} #${node.id}`;
    picture.addEventListener("load", () => { size.textContent = `${picture.naturalWidth} × ${picture.naturalHeight}`; });
    close.addEventListener("click", () => set(node, false));
    box.classList.toggle("selected", !!node.selected);
    box.addEventListener("pointerdown", () => {
        if (node.selected || node.graph !== app.canvas.graph) return;
        app.canvas.deselectAll();
        app.canvas.select(node);
    });
    box.querySelector("header").addEventListener("pointerdown", (down) => {
        if (down.target === close) return;
        const [dx, dy] = [down.clientX - box.offsetLeft, down.clientY - box.offsetTop];
        const move = (event) => { box.style.left = `${event.clientX - dx}px`; box.style.top = `${event.clientY - dy}px`; };
        window.addEventListener("pointermove", move);
        window.addEventListener("pointerup", () => { window.removeEventListener("pointermove", move); remember(node, box); }, { once: true });
    });
    new ResizeObserver(() => remember(node, box)).observe(box);
    document.body.append(box);
    windows.set(node, box);
    return box;
}

function remember(node, box) {
    if (windows.get(node) === box && box.offsetWidth) node.properties[PREVIEW_WINDOW] = { x: box.offsetLeft, y: box.offsetTop, w: box.offsetWidth, h: box.offsetHeight };
}

function nodes(graph) {
    return graph._nodes.flatMap((node) => node.subgraph ? [node, ...nodes(node.subgraph)] : [node]);
}

function sync() {
    const wanted = new Set(nodes(app.graph).filter((node) => node.properties?.[PREVIEW_WINDOW]));
    for (const [node, box] of windows) {
        if (wanted.has(node)) continue;
        windows.delete(node);
        box.remove();
    }
    for (const node of wanted) if (!windows.has(node)) open(node);
}

function set(node, on) {
    if (on) {
        const [x, y] = app.canvasPosToClientPos([node.pos[0] + node.size[0] + 20, node.pos[1]]);
        node.properties[PREVIEW_WINDOW] = { x: Math.round(x), y: Math.round(y), w: 320, h: 360 };
        // A preview that an earlier run left on the node would keep its place there. The page has no call for an extension that takes it away:
        // the canvas draws the preview widget of the node, and Vue nodes draw what a store of the page holds for the node.
        const leftover = node.widgets?.findIndex((widget) => widget.name === "$$canvas-image-preview") ?? -1;
        if (leftover > -1) node.widgets.splice(leftover, 1)[0].onRemove?.();
        node.imgs = undefined;
        document.querySelector("#vue-app")?.__vue_app__?.config.globalProperties.$pinia?._s?.get("nodeOutput")
            ?.revokePreviewsByLocatorId?.(node.graph === app.graph ? `${node.id}` : `${node.graph.id}:${node.id}`);
        app.canvas.setDirty(true, true);
    } else {
        delete node.properties[PREVIEW_WINDOW];
    }
    sync();
}

function nodeOf(executionId) {
    let graph = app.graph, node;
    for (const id of String(executionId).split(":")) {
        node = graph?.getNodeById(id);
        graph = node?.subgraph;
    }
    return node;
}

api.addEventListener("b_preview_with_metadata", ({ detail }) => {
    if (detail.displayNodeId !== DISPLAY_ID_OF_NO_NODE) return;
    const node = nodeOf(detail.nodeId);
    if (!node?.properties?.[PREVIEW_WINDOW]) return;
    const picture = (windows.get(node) ?? open(node)).querySelector("img");
    URL.revokeObjectURL(picture.src);
    picture.src = URL.createObjectURL(detail.blob);
});

app.registerExtension({
    name: "Impact.DetailerPreviewWindow",
    commands: [{
        id: COMMAND,
        label: "Impact: Preview in a window",
        icon: "pi pi-external-link",
        function: () => {
            const selected = [...app.canvas.selectedItems].filter((item) => DETAILERS.has(item.type));
            const on = selected.some((node) => !node.properties[PREVIEW_WINDOW]);
            for (const node of selected) if (!node.properties[PREVIEW_WINDOW] === on) set(node, on);
        },
    }],
    getSelectionToolboxCommands: (item) => DETAILERS.has(item.type) ? [COMMAND] : [],
    afterConfigureGraph: sync,
    beforeRegisterNodeDef(nodeType) {
        if (!DETAILERS.has(nodeType.comfyClass)) return;
        const { onRemoved, onSelected, onDeselected } = nodeType.prototype;
        nodeType.prototype.onRemoved = function () {
            onRemoved?.apply(this, arguments);
            queueMicrotask(sync);
        };
        nodeType.prototype.onSelected = function () {
            onSelected?.apply(this, arguments);
            windows.get(this)?.classList.add("selected");
        };
        nodeType.prototype.onDeselected = function () {
            onDeselected?.apply(this, arguments);
            windows.get(this)?.classList.remove("selected");
        };
    },
});
