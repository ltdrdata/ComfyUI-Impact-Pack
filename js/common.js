import { api } from "../../scripts/api.js";
import { app } from "../../scripts/app.js";

let original_show = app.ui.dialog.show;

export function customAlert(message) {
	try {
		app.extensionManager.toast.addAlert(message);
	}
	catch {
		alert(message);
	}
}

export function isBeforeFrontendVersion(compareVersion) {
    try {
        const frontendVersion = window['__COMFYUI_FRONTEND_VERSION__'];
        if (typeof frontendVersion !== 'string') {
            return false;
        }

        function parseVersion(versionString) {
            const parts = versionString.split('.').map(Number);
            return parts.length === 3 && parts.every(part => !isNaN(part)) ? parts : null;
        }

        const currentVersion = parseVersion(frontendVersion);
        const comparisonVersion = parseVersion(compareVersion);

        if (!currentVersion || !comparisonVersion) {
            return false;
        }

        for (let i = 0; i < 3; i++) {
            if (currentVersion[i] > comparisonVersion[i]) {
                return false;
            } else if (currentVersion[i] < comparisonVersion[i]) {
                return true;
            }
        }

        return false;
    } catch {
        return true;
    }
}

function dialog_show_wrapper(html) {
	if (typeof html === "string") {
		if(html.includes("IMPACT-PACK-SIGNAL: STOP CONTROL BRIDGE")) {
			return;
		}

		this.textElement.innerHTML = html;
	} else {
		this.textElement.replaceChildren(html);
	}
	this.element.style.display = "flex";
}

app.ui.dialog.show = dialog_show_wrapper;


function nodeFeedbackHandler(event) {
	let nodes = app.graph._nodes_by_id;
	let node = nodes[event.detail.node_id];
	if(node) {
		const w = node.widgets.find((w) => event.detail.widget_name === w.name);
		if(w) {
			w.value = event.detail.value;
		}
	}
}

api.addEventListener("impact-node-feedback", nodeFeedbackHandler);


function setMuteState(event) {
	let nodes = app.graph._nodes_by_id;
	let node = nodes[event.detail.node_id];
	if(node) {
		if(event.detail.is_active)
			node.mode = 0;
		else
			node.mode = 2;
	}
}

api.addEventListener("impact-node-mute-state", setMuteState);


// An ID from the server names a node inside a subgraph by its path: '22:21' is node 21 in the subgraph of node 22.
function nodeOfId(id) {
	let graph = app.graph;
	let node;
	for(const part of String(id).split(':')) {
		node = graph?.getNodeById(part);
		graph = node?.subgraph;
	}
	return node;
}

async function bridgeContinue(event) {
	if(nodeOfId(event.detail.node_id)) {
		for(const [ids, mode] of [[event.detail.mutes, 2], [event.detail.actives, 0], [event.detail.bypasses, 4]]) {
			for(const id of ids ?? []) {
				const node = nodeOfId(id);
				if(node) {
					node.mode = mode;
				}
			}
		}

		await app.queuePrompt(0, 1);
	}
}

api.addEventListener("impact-bridge-continue", bridgeContinue);


function addQueue(event) {
	app.queuePrompt(0, 1);
}

api.addEventListener("impact-add-queue", addQueue);


function refreshPreview(event) {
	let node_id = event.detail.node_id;
	let item = event.detail.item;
	let img = new Image();
	img.src = `/view?filename=${item.filename}&subfolder=${item.subfolder}&type=${item.type}&no-cache=${Date.now()}`;
	let node = app.graph._nodes_by_id[node_id];
	if(node)
		node.imgs = [img];
}

api.addEventListener("impact-preview", refreshPreview);


export function readLinkedNumber(node, inputName) {
    try {
        if (!node || !node.graph || !Array.isArray(node.inputs)) {
            return null;
        }
        const inp = node.inputs.find(i => i && i.name === inputName);
        if (!inp || inp.link == null) {
            return null;
        }

        const link = node.graph.links && node.graph.links[inp.link];
        if (!link) {
            return null;
        }

        const originNode = node.graph.getNodeById
            ? node.graph.getNodeById(link.origin_id)
            : null;
        if (!originNode || !Array.isArray(originNode.widgets) || originNode.widgets.length === 0) {
            return null;
        }

        // Only a node that gives its own "value" widget: with that widget linked, or with another widget, the page does not know the number.
        const w = originNode.widgets.find(ww => ww && ww.name === "value");
        if (originNode.inputs?.find(i => i && i.name === "value")?.link != null) {
            return null;
        }
        const v = w ? w.value : null;

        return (typeof v === "number") ? v : null;
    } catch (e) {
        return null;
    }
}

export function getDrawColor(percent, alpha) {
    let h = 360 * percent;
    let s = 50;
    let l = 50;
    l /= 100;
    const a = s * Math.min(l, 1 - l) / 100;
    const f = n => {
        const k = (n + h / 30) % 12;
        const color = l - a * Math.max(Math.min(k - 3, 9 - k, 1), -1);
        return Math.round(255 * color).toString(16).padStart(2, '0');
    };
    return `#${f(0)}${f(8)}${f(4)}${alpha}`;
}

// The linked inputs among `names` whose value the page cannot read, such as one computed during the run.
export function unreadLinkedInputs(node, names) {
    return names.filter(name => node.inputs.find(i => i.name === name)?.link != null && readLinkedNumber(node, name) == null);
}

function drawCenteredLines(ctx, lines, fontSize, x, y, width, height) {
    ctx.save();
    ctx.font = `${fontSize}px sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillStyle = LiteGraph.WIDGET_TEXT_COLOR;
    lines.forEach((line, i) => ctx.fillText(line, x + width / 2, y + height / 2 + (i - (lines.length - 1) / 2) * fontSize * 4 / 3));
    ctx.restore();
}

// Drawn in place of the rectangle while an input it is drawn from is unread.
export function drawPreviewUnavailable(ctx, inputNames, x, y, width, height) {
    drawCenteredLines(ctx, ["Preview unavailable:", ...inputNames.map(name => `${name} is linked`)], 12, x, y, width, height);
}

// Drawn in the empty blur bar while blur_radius is unread.
export function drawBlurUnavailable(ctx, x, y, width, height) {
    drawCenteredLines(ctx, ["blur_radius is linked"], 9, x, y, width, height);
}

export function computeCanvasSize(node, size, minHeight, minWidth) {
    if (typeof minHeight !== 'number' || typeof minWidth !== 'number') {
        console.warn('[computeCanvasSize] minHeight and minWidth are required parameters');
        return;
    }

    if (!node.widgets?.length || node.widgets[0].last_y == null) {
        return;
    }

    const NODE_WIDGET_HEIGHT = (typeof LiteGraph !== 'undefined' && LiteGraph.NODE_WIDGET_HEIGHT)
        ? LiteGraph.NODE_WIDGET_HEIGHT
        : 20;

    let y = node.widgets[0].last_y + 5;
    let freeSpace = size[1] - y;

    let widgetHeight = 0;
    for (let i = 0; i < node.widgets.length; i++) {
        const w = node.widgets[i];
        if (w.type !== "customCanvas") {
            if (w.computeSize) {
                widgetHeight += w.computeSize()[1] + 4;
            } else {
                widgetHeight += NODE_WIDGET_HEIGHT + 5;
            }
        }
    }

    freeSpace -= widgetHeight;

    if (freeSpace < minHeight) {
        freeSpace = minHeight;
    }

    const targetHeight = y + widgetHeight + freeSpace;
    if (node.size[1] !== targetHeight) {
        node.size[1] = targetHeight;
        node.graph.setDirtyCanvas(true);
    }

    if (node.size[0] < minWidth) {
        node.size[0] = minWidth;
        node.graph.setDirtyCanvas(true);
    }

    for (const w of node.widgets) {
        w.y = y;
        if (w.type === "customCanvas") {
            y += freeSpace;
        } else if (w.computeSize) {
            y += w.computeSize()[1] + 4;
        } else {
            y += NODE_WIDGET_HEIGHT + 4;
        }
    }

    node.canvasHeight = freeSpace;
}
