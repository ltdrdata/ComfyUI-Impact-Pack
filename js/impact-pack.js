import { ComfyApp, app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { customAlert, isBeforeFrontendVersion } from "./common.js";

const is_legacy_front = () => isBeforeFrontendVersion('1.16.9');

// Promoted controls run after the interior widget hooks in the same queue phase.
const paused_seed_controls = new Map();
const wildcard_seed_modes = new WeakMap();
let seed_control_phase = false;
function restore_seed_control(control) {
	if (!paused_seed_controls.has(control)) return;
	control.value = paused_seed_controls.get(control);
	paused_seed_controls.delete(control);
}

function finish_seed_control_phase() {
	const redraw = seed_control_phase === 'afterQueued' && paused_seed_controls.size > 0;
	seed_control_phase = false;
	for (const control of paused_seed_controls.keys()) restore_seed_control(control);
	// Core draws before this microtask; refresh restored controls before paint.
	if (redraw && typeof app.canvas?.draw === 'function') app.canvas.draw(true, true);
}

function begin_seed_control_phase(hook) {
	if (seed_control_phase) return;
	seed_control_phase = hook;
	queueMicrotask(finish_seed_control_phase);
}

function promoted_target(host, name) {
	const graph = host.subgraph;
	const slot = graph.inputNode.slots.find((slot) => slot.name === name);
	if (!slot) return;
	for (const id of slot.linkIds) {
		const link = graph.getLink(id);
		if (!link) continue;
		const target = link.resolve(graph);
		if (!target || !target.inputNode || !target.input) continue;
		const node = target.inputNode;
		const widget = node.isSubgraphNode() ? target.input : node.getWidgetFromSlot(target.input);
		if (widget) return { node, name: widget.name };
	}
}

function promoted_seed_source(host, name) {
	const hosts = [];
	while (host.isSubgraphNode()) {
		if (hosts.includes(host)) return;
		hosts.push(host);
		const target = promoted_target(host, name);
		if (!target) return;
		host = target.node;
		name = target.name;
	}
	if (name === 'seed' && wildcard_seed_modes.has(host)) return { node: host, hosts };
}

function promoted_wildcard_mode(node, hosts) {
	let mode = wildcard_seed_modes.get(node).value;
	let name = 'mode';
	for (const host of hosts.slice().reverse()) {
		const input = host.inputs.find((input) => {
			const source = promoted_target(host, input.name);
			return source && source.node === node && source.name === name;
		});
		if (!input) break;
		mode = host.getWidgetFromSlot(input).value;
		if (mode == null) return;
		name = input.name;
		node = host;
	}
	return mode;
}

if(is_legacy_front()) {
	customAlert("An outdated version(<1.16.9) of the `comfyui-frontend-package` is installed. It is not compatible with the current version of the Impact Pack.");
}

let wildcards_list = [];
let wildcard_status = {
	on_demand_mode: false,
	total_available: 0,
	loaded_count: 0,
	last_update: null
};

async function load_wildcards() {
	let res = await api.fetchApi('/impact/wildcards/list');
	let data = await res.json();
	wildcards_list = data.data;
}

async function load_wildcard_status() {
	try {
		let res = await api.fetchApi('/impact/wildcards/list/loaded');
		let data = await res.json();
		wildcard_status = {
			on_demand_mode: data.on_demand_mode || false,
			total_available: data.total_available || 0,
			loaded_count: data.data ? data.data.length : 0,
			last_update: new Date()
		};
	} catch (error) {
		console.error('Failed to load wildcard status:', error);
	}
}

export function get_wildcard_label() {
	if (wildcard_status.on_demand_mode) {
		return `Select Wildcard 🔵 On-Demand: ${wildcard_status.loaded_count} loaded`;
	} else {
		return `Select Wildcard 🟢 Full Cache`;
	}
}

export function is_wildcard_label(value) {
	return value === "Select the Wildcard to add to the text" ||
	       value.startsWith("Select Wildcard 🔵 On-Demand:") ||
	       value === "Select Wildcard 🟢 Full Cache";
}

const wildcard_widgets = new WeakMap();
let shown_wildcards;

async function refresh_wildcards() {
	await Promise.all([load_wildcards(), load_wildcard_status()]);
	const now = [get_wildcard_label(), ...wildcards_list].join();
	if (now === shown_wildcards) return;
	shown_wildcards = now;
	if (!app.canvas) return;

	for (const node of nodes_with_those_in_subgraphs(app.graph)) {
		const widget = wildcard_widgets.get(node);
		// Nodes 2.0 draws a copy of the options, which stays the same when only the results of the getters change.
		if (widget)
			widget.options = Object.defineProperties({}, Object.getOwnPropertyDescriptors(widget.options));
	}
	app.canvas.setDirty(true);
}

refresh_wildcards();

export function get_wildcards_list() {
	return wildcards_list;
}

// Since frontend 1.61.3 a list of Nodes 2.0 opens as folders, but only for values that look like file paths.
const is_folder_list = () => LiteGraph.vueNodesMode && !isBeforeFrontendVersion('1.61.3');

function wildcard_to_path(wildcard) {
	return wildcard.replace(/^__(.+)__$/, '$1.txt');
}

function path_to_wildcard(path) {
	return path.replace(/^(.+)\.txt$/, '__$1__');
}

export { load_wildcard_status };

// temporary implementation (copying from https://github.com/pythongosssss/ComfyUI-WD14-Tagger)
class ImpactProgressBadge {
	constructor() {
		if (!window.__progress_badge__) {
			window.__progress_badge__ = Symbol("__impact_progress_badge__");
		}
		this.symbol = window.__progress_badge__;
	}

	getState(node) {
		return node[this.symbol] || {};
	}

	setState(node, state) {
		node[this.symbol] = state;
		app.canvas.setDirty(true);
	}

	addStatusHandler(nodeType) {
		if (nodeType[this.symbol]?.statusTagHandler) {
			return;
		}
		if (!nodeType[this.symbol]) {
			nodeType[this.symbol] = {};
		}
		nodeType[this.symbol] = {
			statusTagHandler: true,
		};

		api.addEventListener("impact/update_status", ({ detail }) => {
			let { node, progress, text } = detail;
			const n = app.graph.getNodeById(+(node || app.runningNodeId));
			if (!n) return;
			const state = this.getState(n);
			state.status = Object.assign(state.status || {}, { progress: text ? progress : null, text: text || null });
			this.setState(n, state);
		});

		const self = this;
		const onDrawForeground = nodeType.prototype.onDrawForeground;
		nodeType.prototype.onDrawForeground = function (ctx) {
			const r = onDrawForeground?.apply?.(this, arguments);
			const state = self.getState(this);
			if (!state?.status?.text) {
				return r;
			}

			const { fgColor, bgColor, text, progress, progressColor } = { ...state.status };

			ctx.save();
			ctx.font = "12px sans-serif";
			const sz = ctx.measureText(text);
			ctx.fillStyle = bgColor || "dodgerblue";
			ctx.beginPath();
			ctx.roundRect(0, -LiteGraph.NODE_TITLE_HEIGHT - 20, sz.width + 12, 20, 5);
			ctx.fill();

			if (progress) {
				ctx.fillStyle = progressColor || "green";
				ctx.beginPath();
				ctx.roundRect(0, -LiteGraph.NODE_TITLE_HEIGHT - 20, (sz.width + 12) * progress, 20, 5);
				ctx.fill();
			}

			ctx.fillStyle = fgColor || "#fff";
			ctx.fillText(text, 6, -LiteGraph.NODE_TITLE_HEIGHT - 6);
			ctx.restore();
			return r;
		};
	}
}

const input_tracking = {};
const input_dirty = {};
const output_tracking = {};

function progressExecuteHandler(event) {
	if(event.detail?.output?.aux){
		const id = event.detail.node;
		if(input_tracking.hasOwnProperty(id)) {
			if(input_tracking.hasOwnProperty(id) && input_tracking[id][0] != event.detail.output.aux[0]) {
				input_dirty[id] = true;
			}
			else{

			}
		}

		input_tracking[id] = event.detail.output.aux;
	}
}

function receiver_link_id(node) {
	const link = node.graph.getLink(node.inputs.find((input) => input.name == 'link_id')?.link);
	if(!link)
		return node.widgets.find((widget) => widget.name == 'link_id').value;

	const value_widget_of_source = node.graph.getNodeById(link.origin_id)?.widgets?.[0];
	return value_widget_of_source?.value;
}

function nodes_with_those_in_subgraphs(graph) {
	return graph._nodes.flatMap((node) => node.subgraph ? [node, ...nodes_with_those_in_subgraphs(node.subgraph)] : [node]);
}

function imgSendHandler(event) {
	if(event.detail.images.length > 0){
		let data = event.detail.images[0];
		let filename = `${data.filename} [${data.type}]`;

		let nodes = nodes_with_those_in_subgraphs(app.graph);
		for(let i in nodes) {
			if(nodes[i].type == 'ImageReceiver') {
				if(receiver_link_id(nodes[i]) == event.detail.link_id) {
					if(data.subfolder)
						nodes[i].widgets[0].value = `${data.subfolder}/${data.filename} [${data.type}]`;
					else
						nodes[i].widgets[0].value = `${data.filename} [${data.type}]`;

					let img = new Image();
					img.onload = (event) => {
						nodes[i].imgs = [img];
						nodes[i].size[1] = Math.max(200, nodes[i].size[1]);
						app.canvas.setDirty(true);
					};
					img.src = `/view?filename=${data.filename}&type=${data.type}&subfolder=${data.subfolder}`+app.getPreviewFormatParam();
				}
			}
		}
	}
}


function latentSendHandler(event) {
	if(event.detail.images.length > 0){
		let data = event.detail.images[0];
		let filename = `${data.filename} [${data.type}]`;

		let nodes = nodes_with_those_in_subgraphs(app.graph);
		for(let i in nodes) {
			if(nodes[i].type == 'LatentReceiver') {
				if(receiver_link_id(nodes[i]) == event.detail.link_id) {
					if(data.subfolder)
						nodes[i].widgets[0].value = `${data.subfolder}/${data.filename} [${data.type}]`;
					else
						nodes[i].widgets[0].value = `${data.filename} [${data.type}]`;

					let img = new Image();
					img.src = `/view?filename=${data.filename}&type=${data.type}&subfolder=${data.subfolder}`+app.getPreviewFormatParam();
					nodes[i].imgs = [img];
					nodes[i].size[1] = Math.max(200, nodes[i].size[1]);
				}
			}
		}
	}
}


function valueSendHandler(event) {
	let nodes = nodes_with_those_in_subgraphs(app.graph);
	for(let i in nodes) {
		if(nodes[i].type == 'ImpactValueReceiver') {
			if(receiver_link_id(nodes[i]) == event.detail.link_id) {
				nodes[i].widgets[1].value = event.detail.value;

				let typ = typeof event.detail.value;
				if(typ == 'string') {
					nodes[i].widgets[0].value = "STRING";
				}
				else if(typ == "boolean") {
					nodes[i].widgets[0].value = "BOOLEAN";
				}
				else if(typ != "number") {
					nodes[i].widgets[0].value = typeof event.detail.value;
				}
				else if(Number.isInteger(event.detail.value)) {
					nodes[i].widgets[0].value = "INT";
				}
				else {
					nodes[i].widgets[0].value = "FLOAT";
				}
			}
		}
	}
}


const impactProgressBadge = new ImpactProgressBadge();

function fit_select(select, linked) {
	const linked_count = linked.filter(Boolean).length;
	if(!linked_count)
		return;
	const linked_before = linked.slice(0, select.value - 1).filter(Boolean).length;
	const names_linked = linked[select.value - 1];
	select.value = names_linked ? linked_before + 1 : Math.max(linked_before, 1);
	select.options.max = linked_count;
}

api.addEventListener("stop-iteration", () => {
	// Run (Instant) repeats while the queue mode is 'instant-running'; Run (On Change) has no idle state.
	const queue = app.extensionManager.queueSettings;
	if(queue.mode == 'instant-running')
		queue.mode = 'instant-idle';
	else if(queue.mode == 'change')
		queue.mode = 'disabled';

	app.ui.autoQueueEnabled = false;
	document.getElementById("autoQueueCheckbox").checked = false;
});
api.addEventListener("value-send", valueSendHandler);
api.addEventListener("img-send", imgSendHandler);
api.addEventListener("latent-send", latentSendHandler);
api.addEventListener("executed", progressExecuteHandler);

api.addEventListener("executed", async (event) => {
	if (wildcard_status.on_demand_mode)
		await refresh_wildcards();
});

app.registerExtension({
	name: "Comfy.Impack",
	setup() {
		const original = app.graphToPrompt;
		app.graphToPrompt = function (...args) {
			finish_seed_control_phase();
			return original.apply(this, args);
		};
	},

	commands: [
		{
			id: 'refresh-impact-wildcard',
			label: 'Impact: Refresh Wildcard',
			function: async () => {
				await api.fetchApi('/impact/wildcards/refresh');
				await refresh_wildcards();
				app.extensionManager.toast.add({
					severity: 'info',
					summary: 'Refreshed!',
					detail: 'Impact Wildcard List is refreshed!!',
					life: 3000
				});
			}
		}
	],

	menuCommands: [
		{
			path: ['Edit'],
			commands: ['refresh-impact-wildcard']
		}
	],

	settings: [
		{
			id: "Impact.Switch.NameInputs",
			category: ["Impact Pack", "Switch (Any)", "Name inputs"],
			name: "Name inputs after the connected node",
			tooltip: "A link to an input of Switch (Any) that has no label labels it '<number> - <title of the linked node>', which selected_label returns. A label typed by hand is never changed.",
			type: "boolean",
			defaultValue: false
		}
	],

	loadedGraphNode(node, app) {
		if (node.comfyClass == "MaskPainter") {
			input_dirty[node.id + ""] = true;
		}
	},

	async beforeRegisterNodeDef(nodeType, nodeData, app) {
		if (nodeData.name == "IterativeLatentUpscale" || nodeData.name == "IterativeImageUpscale"
			|| nodeData.name == "RegionalSampler"|| nodeData.name == "RegionalSamplerAdvanced") {
			impactProgressBadge.addStatusHandler(nodeType);
		}

		if(nodeData.name == "ImpactControlBridge") {
			nodeType.prototype.onConnectionsChange = function (type, index, connected, link_info) {
				if(index != 0 || !link_info || this.inputs[0].type != '*')
					return;

				let slot_type = '*';

				if(type == 2) {
					slot_type = link_info.type;
				}
				else {
					const node = app.graph.getNodeById(link_info.origin_id);
					slot_type = node?.outputs[link_info.origin_slot]?.type ?? link_info.type ?? '*';
				}

				this.inputs[0].type = slot_type;
				this.outputs[0].type = slot_type;
				this.outputs[0].label = slot_type;
			}
		}

		if(nodeData.name == "ImpactConditionalBranch" || nodeData.name == "ImpactConditionalBranchSelMode") {
			nodeType.prototype.onConnectionsChange = function (type, index, connected, link_info) {
				if(!link_info || this.inputs[0].type != '*')
					return;

				if(index >= 2)
					return;

				let slot_type = '*';

				if(type == 2) {
					slot_type = link_info.type;
				}
				else {
					const node = app.graph.getNodeById(link_info.origin_id);
					slot_type = node?.outputs[link_info.origin_slot]?.type ?? link_info.type ?? '*';
				}

				this.inputs[0].type = slot_type;
				this.inputs[1].type = slot_type;
				this.outputs[0].type = slot_type;
				this.outputs[0].label = slot_type;
			}
		}

		if(nodeData.name == "ImpactCompare") {
			nodeType.prototype.onConnectionsChange = function (type, index, connected, link_info) {
				if(!link_info || this.inputs[0].type != '*' || type == 2)
					return;

				const node = app.graph.getNodeById(link_info.origin_id);
				const slot_type = node?.outputs[link_info.origin_slot]?.type ?? link_info.type ?? '*';

				this.inputs[0].type = slot_type;
				this.inputs[1].type = slot_type;
			}
		}

		if(nodeData.name == "ImpactSelectNthItemOfAnyList") {
			nodeType.prototype.onConnectionsChange = function (type, index, connected, link_info) {
				if(!link_info || this.inputs[0].type != '*')
					return;

				if(index >= 2)
					return;

				let slot_type = '*';

				if(type == 2) {
					slot_type = link_info.type;
				}
				else {
					const node = app.graph.getNodeById(link_info.origin_id);
					slot_type = node?.outputs[link_info.origin_slot]?.type ?? link_info.type ?? '*';
				}

				this.inputs[0].type = slot_type;
				this.outputs[0].type = slot_type;
				this.outputs[0].label = slot_type;
			}
		}

		if(nodeData.name === 'ImpactInversedSwitch') {
			nodeData.output = ['*'];
			nodeData.output_is_list = [false];
			nodeData.output_name = ['output1'];

			const onConnectionsChange = nodeType.prototype.onConnectionsChange;
			nodeType.prototype.onConnectionsChange = function (type, index, connected, link_info) {
				if(!link_info)
					return;

				const stackTrace = new Error().stack;

				if(stackTrace.includes('convertToSubgraph') || stackTrace.includes('Subgraph.configure')) {
					return;
				}

				if(type == 2) {
					if(connected){
						if(app.graph._nodes_by_id[link_info.target_id]?.type == 'Reroute') {
							app.graph._nodes_by_id[link_info.target_id].disconnectInput(link_info.target_slot);
						}

						if(this.outputs[0].type == '*'){
							if(link_info.type == '*' && app.graph.getNodeById(link_info.target_id).inputs[link_info.target_slot].type != '*') {
								app.graph._nodes_by_id[link_info.target_id].disconnectInput(link_info.target_slot);
							}
							else {
								this.outputs[0].type = link_info.type;
								this.outputs[0].name = link_info.type;

								for(let i in this.inputs) {
									if(this.inputs[i].name != 'select')
										this.inputs[i].type = link_info.type;
								}
							}
						}
					}
				}
				else {
					if(app.graph._nodes_by_id[link_info.origin_id]?.type == 'Reroute')
						this.disconnectInput(link_info.target_slot);

					if(this.inputs[0].type == '*'){
						const node = app.graph.getNodeById(link_info.origin_id);
						let origin_type = node?.outputs[link_info.origin_slot]?.type;

						if(origin_type==undefined) {
							return;
						}

						for(let i in this.inputs) {
							if(this.inputs[i].name != 'select')
								this.inputs[i].type = origin_type;
						}

						this.outputs[0].type = origin_type;
						this.outputs[0].name = 'output1';
					}

					return;
				}

				if(stackTrace.includes('loadGraphData') || app.configuringGraph)
					return;

				if (!connected && this.outputs.length > 1) {
					if(
						!stackTrace.includes('LGraphNode.prototype.connect') &&
						!stackTrace.includes('LGraphNode.connect')) {
							if(this.outputs[link_info.origin_slot].links.length == 0) {
								this.removeOutput(link_info.origin_slot);
							}
					}
				}

				let slot_i = 1;
				for (let i = 0; i < this.outputs.length; i++) {
					this.outputs[i].name = `output${slot_i}`
					if (this.outputs[i].slot_index === undefined) {
						this.outputs[i].slot_index = i;
					}
					slot_i++;
				}

				if(connected) {
					let last_slot_index = this.outputs.length - 1;
					if (last_slot_index == link_info.origin_slot) {
						this.addOutput(`output${slot_i}`, this.outputs[0].type);
					}
				}

				let select_slot = this.inputs.find(x => x.name == "select");
				if(this.widgets?.length) {
					this.widgets[0].options.max = select_slot?this.outputs.length-1:this.outputs.length;
					this.widgets[0].value = Math.min(this.widgets[0].value, this.widgets[0].options.max);
					if(this.widgets[0].options.max > 0 && this.widgets[0].value == 0)
						this.widgets[0].value = 1;
				}
			}

			const onAfterGraphConfigured = nodeType.prototype.onAfterGraphConfigured;
			nodeType.prototype.onAfterGraphConfigured = function () {
				onAfterGraphConfigured?.apply(this, arguments);

				const outputs = [...this.outputs];
				const linked = outputs.map(output => !!output.links?.length);
				fit_select(this.widgets[0], linked);

				const spare = outputs[linked.lastIndexOf(true) + 1];
				outputs.forEach((output, i) => {
					if(!linked[i] && output !== spare)
						this.removeOutput(this.outputs.indexOf(output));
				});

				this.outputs.forEach((output, i) => output.name = `output${i + 1}`);
				if(!spare)
					this.addOutput(`output${this.outputs.length + 1}`, this.outputs[0].type);
			}
		}

		if (nodeData.name === 'ImpactMakeImageList' || nodeData.name === 'ImpactMakeImageBatch' ||
		    nodeData.name === 'ImpactMakeMaskList' || nodeData.name === 'ImpactMakeMaskBatch' ||
			nodeData.name === 'ImpactMakeAnyList' || nodeData.name === 'CombineRegionalPrompts' ||
			nodeData.name === 'ImpactCombineConditionings' || nodeData.name === 'ImpactConcatConditionings' ||
			nodeData.name === 'ImpactSEGSConcat' ||
			nodeData.name === 'ImpactSwitch' || nodeData.name === 'LatentSwitch' || nodeData.name == 'SEGSSwitch') {
			var input_name = "input";

			switch(nodeData.name) {
			case 'ImpactMakeImageList':
			case 'ImpactMakeImageBatch':
				input_name = "image";
				break;

			case 'ImpactMakeMaskList':
			case 'ImpactMakeMaskBatch':
				input_name = "mask";
				break;

			case 'ImpactMakeAnyList':
				input_name = "value";
				break;

			case 'ImpactSEGSConcat':
				input_name = "segs";
				break;

			case 'CombineRegionalPrompts':
				input_name = "regional_prompts";
				break;

			case 'ImpactCombineConditionings':
			case 'ImpactConcatConditionings':
				input_name = "conditioning";
				break;

			case 'LatentSwitch':
				input_name = "input";
				break;

			case 'SEGSSwitch':
				input_name = "input";
				break;

			case 'ImpactSwitch':
				input_name = "input";
			}

			// A label is the setting's own while it is what the setting writes for the node linked to the input.
			const auto_label = (input, origin) => origin?.title && `${input.name.slice(input_name.length)} - ${origin.title}`;

			const number_inputs = (node, name_inputs, just_linked) => {
				let slot_i = 1;
				for (let i = 0; i < node.inputs.length; i++) {
					let input_i = node.inputs[i];
					if(input_i.name != 'select'&& input_i.name != 'sel_mode') {
						const origin = name_inputs && node.getInputNode(i);
						const named = origin && (input_i.label == auto_label(input_i, origin) || input_i === just_linked && !input_i.label);
						input_i.name = `${input_name}${slot_i}`
						if(named)
							input_i.label = auto_label(input_i, origin);
						slot_i++;
					}
				}
				return slot_i;
			};

			const onConnectionsChange = nodeType.prototype.onConnectionsChange;
			nodeType.prototype.onConnectionsChange = function (type, index, connected, link_info) {
				const stackTrace = new Error().stack;

				if(stackTrace.includes('convertToSubgraph') || stackTrace.includes('Subgraph.configure')) {
					return;
				}

				if(stackTrace.includes('loadGraphData') || app.configuringGraph)
					return;

				if(stackTrace.includes('pasteFromClipboard')) {
					if(this.widgets?.[0]) {
						this.widgets[0].options.max = this.inputs.length-3;
						this.widgets[0].value = Math.min(this.widgets[0].value, this.widgets[0].options.max);
					}
					return;
				}

				if(!link_info)
					return;

				if(type == 2) {
					if(connected && index == 0){
						if(nodeData.name == 'ImpactSwitch' && app.graph._nodes_by_id[link_info.target_id]?.type == 'Reroute') {
							app.graph._nodes_by_id[link_info.target_id].disconnectInput(link_info.target_slot);
						}

						if(this.outputs[0].type == '*'){
							if(link_info.type == '*' && app.graph.getNodeById(link_info.target_id).inputs[link_info.target_slot].type != '*') {
								app.graph._nodes_by_id[link_info.target_id].disconnectInput(link_info.target_slot);
							}
							else {
								this.outputs[0].type = link_info.type;
								this.outputs[0].label = link_info.type;
								this.outputs[0].name = link_info.type;

								for(let i in this.inputs) {
									let input_i = this.inputs[i];
									if(input_i.name != 'select' && input_i.name != 'sel_mode')
										input_i.type = link_info.type;
								}
							}
						}
					}

					return;
				}
				else {
					if(nodeData.name == 'ImpactSwitch' && app.graph._nodes_by_id[link_info.origin_id]?.type == 'Reroute')
						this.disconnectInput(link_info.target_slot);

					if(this.inputs[index].name == 'select' || this.inputs[index].name == 'sel_mode')
						return;

					if(this.inputs[0].type == '*'){
						const node = app.graph.getNodeById(link_info.origin_id);

						if(node) {
							let origin_type = node.outputs[link_info.origin_slot]?.type;
							for(let i in this.inputs) {
								let input_i = this.inputs[i];
								if(input_i.name != 'select' && input_i.name != 'sel_mode')
									input_i.type = origin_type;
							}

							this.outputs[0].type = origin_type;
							this.outputs[0].label = origin_type;
							this.outputs[0].name = origin_type;
						}
					}
				}

				let widget_count = 0;
				let name_inputs = false;
				if(nodeData.name == 'ImpactSwitch' || nodeData.name == 'LatentSwitch' || nodeData.name == 'SEGSSwitch') {
					widget_count += 1;
					name_inputs = app.extensionManager.setting.get('Impact.Switch.NameInputs');
				}

				if(name_inputs && !connected && this.inputs[index].label == auto_label(this.inputs[index], this.graph.getNodeById(link_info.origin_id)))
					this.inputs[index].label = undefined;

				if (!connected && (this.inputs.length > widget_count+1)) {
					if(
						!stackTrace.includes('LGraphNode.prototype.connect') &&
						!stackTrace.includes('LGraphNode.connect') &&
						!stackTrace.includes('loadGraphData') &&
						this.inputs[index].name != 'select') {
						    this.removeInput(index);
					}
				}

				const slot_i = number_inputs(this, name_inputs, connected && this.inputs[index]);

				if(connected) {
					this.addInput(`${input_name}${slot_i}`, this.outputs[0].type);
				}

				if(this.widgets?.[0]) {
					this.widgets[0].options.max = this.inputs.length-3;
					this.widgets[0].value = Math.min(this.widgets[0].value, this.widgets[0].options.max);
					if(this.widgets[0].options.max > 0 && this.widgets[0].value == 0)
						this.widgets[0].value = 1;
				}
			}

			if(nodeData.name == 'ImpactSwitch' || nodeData.name == 'LatentSwitch' || nodeData.name == 'SEGSSwitch') {
				const onAfterGraphConfigured = nodeType.prototype.onAfterGraphConfigured;
				nodeType.prototype.onAfterGraphConfigured = function () {
					onAfterGraphConfigured?.apply(this, arguments);

					const dynamic_inputs = this.inputs.filter(input_i => input_i.name != 'select' && input_i.name != 'sel_mode');
					const linked = dynamic_inputs.map(input_i => input_i.link != null);
					fit_select(this.widgets[0], linked);

					const spare = dynamic_inputs[linked.lastIndexOf(true) + 1];
					dynamic_inputs.forEach((input_i, i) => {
						if(!linked[i] && input_i !== spare)
							this.removeInput(this.inputs.indexOf(input_i));
					});

					const slot_i = number_inputs(this, app.extensionManager.setting.get('Impact.Switch.NameInputs'));
					if(!spare)
						this.addInput(`${input_name}${slot_i}`, this.outputs[0].type);
				}
			}
		}
	},

	nodeCreated(node, app) {
		if (typeof node.isSubgraphNode === 'function' && node.isSubgraphNode() && typeof node.getWidgetFromSlot === 'function') {
			const original = node.getWidgetFromSlot;
			node.getWidgetFromSlot = function (input, ...args) {
				const widget = original.call(this, input, ...args);
				if (!seed_control_phase || !widget || !input?.widgetId || input.link != null) return widget;
				let seed, mode;
				try {
					const source = promoted_seed_source(this, input.name);
					if (!source) return widget;
					seed = source.node.widgets.find((widget) => widget.name === 'seed');
					for (const control of seed.linkedWidgets) restore_seed_control(control);
					mode = promoted_wildcard_mode(source.node, source.hosts);
				} catch {
					return widget;
				}
				if (mode === 'fixed' || mode === false) {
					for (const control of seed.linkedWidgets) {
						paused_seed_controls.set(control, control.value);
						control.value = 'fixed';
					}
				}
				return widget;
			};
		}
		if(node.comfyClass == "MaskPainter") {
			node.addWidget("button", "Edit mask", null, () => {
				ComfyApp.copyToClipspace(node);
				ComfyApp.clipspace_return_node = node;
				ComfyApp.open_maskeditor();
			});
		}

		switch(node.comfyClass) {
			case "ToDetailerPipe":
			case "ToDetailerPipeSDXL":
			case "BasicPipeToDetailerPipe":
			case "BasicPipeToDetailerPipeSDXL":
			case "EditDetailerPipe":
			case "FaceDetailer":
			case "DetailerForEach":
			case "DetailerForEachDebug":
			case "DetailerForEachPipe":
			case "DetailerForEachDebugPipe":
				{
					for(let i in node.widgets) {
						let widget = node.widgets[i];
						if(widget.type === "customtext") {
							widget.dynamicPrompts = false;
							widget.inputEl.placeholder = "wildcard spec: if kept empty, this option will be ignored";
							widget.serializeValue = () => {
								return node.widgets[i].value;
							};
						}
					}
				}
				break;
		}

		if(node.comfyClass == "ImpactSEGSLabelFilter" || node.comfyClass == "SEGSLabelFilterDetailerHookProvider") {
			node._value = node.widgets[0].value;
			node.widgets[0].callback = (value, canvas, node, pos, e) => {
				if(node) {
					if(node.widgets[1].value.trim() != "" && !node.widgets[1].value.trim().endsWith(","))
						node.widgets[1].value += ", "

					node.widgets[1].value += value;
					if(node.widgets_values)
						node.widgets_values[1] = node.widgets[1].value;
				}
			}

			Object.defineProperty(node.widgets[0], "value", {
				set: (value) => {
						node._value = value;
					},
				get: () => {
						return node._value;
					 }
			});
		}

		if(node.comfyClass == "UltralyticsDetectorProvider") {
			let model_name_widget = node.widgets.find((w) => w.name === "model_name");
			let orig_draw = node.onDrawForeground;
			node.onDrawForeground = function (ctx) {
				const r = orig_draw?.apply?.(this, arguments);

				let is_seg = model_name_widget.value?.startsWith('segm/') || model_name_widget.value?.includes('-seg');
				if(!is_seg) {
					var slot_pos = new Float32Array(2);
					var pos = node.getConnectionPos(false, 1, slot_pos);

					pos[0] -= node.pos[0] - 10;
					pos[1] -= node.pos[1];

					ctx.beginPath();
					ctx.strokeStyle = "red";
					ctx.lineWidth = 4;
					ctx.moveTo(pos[0] - 5, pos[1] - 5);
					ctx.lineTo(pos[0] + 5, pos[1] + 5);
					ctx.moveTo(pos[0] + 5, pos[1] - 5);
					ctx.lineTo(pos[0] - 5, pos[1] + 5);
					ctx.stroke();
				}
			}
		}

		if(
		node.comfyClass == "ImpactWildcardEncode" || node.comfyClass == "ImpactWildcardProcessor"
		|| node.comfyClass == "ToDetailerPipe" || node.comfyClass == "ToDetailerPipeSDXL"
		|| node.comfyClass == "EditDetailerPipe" || node.comfyClass == "EditDetailerPipeSDXL"
		|| node.comfyClass == "BasicPipeToDetailerPipe" || node.comfyClass == "BasicPipeToDetailerPipeSDXL") {
			node._value = "Select the LoRA to add to the text";
			node._wvalue = "Select the Wildcard to add to the text";

			var tbox_id = 0;
			var combo_id = 3;
			var has_lora = true;

			switch(node.comfyClass){
				case "ImpactWildcardEncode":
					tbox_id = 0;
					combo_id = 3;
					break;

				case "ImpactWildcardProcessor":
					tbox_id = 0;
					combo_id = 4;
					has_lora = false;
					break;

				case "ToDetailerPipe":
				case "ToDetailerPipeSDXL":
				case "EditDetailerPipe":
				case "EditDetailerPipeSDXL":
				case "BasicPipeToDetailerPipe":
				case "BasicPipeToDetailerPipeSDXL":
					tbox_id = 0;
					combo_id = 1;
					break;
			}

			node.widgets[combo_id+1].callback = async (value, canvas, node, pos, e) => {
					if(node) {
						if(node.widgets[tbox_id].value != '')
							node.widgets[tbox_id].value += ', '

						node.widgets[tbox_id].value += node._wildcard_value;

						if (wildcard_status.on_demand_mode)
							await refresh_wildcards();
					}
			}

			// Nodes 2.0 shows the value kept by the widget class instead of the label from the getter below.
			const wildcard_widget = node.widgets[combo_id+1];
			wildcard_widgets.set(node, wildcard_widget);
			const show_wildcard_placeholder = () => Reflect.set(Object.getPrototypeOf(wildcard_widget), "value", "", wildcard_widget);

			Object.defineProperty(wildcard_widget.options, "placeholder", { get: get_wildcard_label, enumerable: true });

			const onAdded = node.onAdded;
			node.onAdded = function () {
				onAdded?.apply(this, arguments);
				show_wildcard_placeholder();
			};

			Object.defineProperty(node.widgets[combo_id+1], "value", {
				set: (value) => {
				if (!is_wildcard_label(value))
					node._wildcard_value = path_to_wildcard(value);
				show_wildcard_placeholder();
				},
				get: () => { return get_wildcard_label(); }
			});

			Object.defineProperty(node.widgets[combo_id+1].options, "values", {
				set: (x) => {},
				get: () => {
					return is_folder_list() ? wildcards_list.map(wildcard_to_path) : wildcards_list;
				}
			});

			if(has_lora) {
				node.widgets[combo_id].callback = (value, canvas, node, pos, e) => {
					if(node) {
						let lora_name = node._value;
						if(lora_name.endsWith('.safetensors')) {
							lora_name = lora_name.slice(0, -12);
						}

						node.widgets[tbox_id].value += `<lora:${lora_name}>`;
						if(node.widgets_values) {
							node.widgets_values[tbox_id] = node.widgets[tbox_id].value;
						}
					}
				}

				Object.defineProperty(node.widgets[combo_id], "value", {
					set: (value) => {
							if (value !== "Select the LoRA to add to the text")
								node._value = value;
						},

					get: () => { return "Select the LoRA to add to the text"; }
				});
			}

			if(has_lora) {
				node.widgets[combo_id].serializeValue = () => { return "Select the LoRA to add to the text"; }
			}
			node.widgets[combo_id+1].serializeValue = () => { return "Select the Wildcard to add to the text"; }
		}

		if(node.comfyClass == "ImpactWildcardProcessor" || node.comfyClass == "ImpactWildcardEncode") {
			node.widgets[0].inputEl.placeholder = "Wildcard Prompt (User input)";
			node.widgets[1].inputEl.placeholder = "Populated Prompt (Will be generated automatically)";
			node.widgets[1].inputEl.disabled = true;

			const populated_text_widget = node.widgets.find((w) => w.name == 'populated_text');
			const mode_widget = node.widgets.find((w) => w.name == 'mode');

			Object.defineProperty(mode_widget, "value", {
				set: (value) => {
						if(value == true)
							node._mode_value = "populate";
						else if(value == false)
							node._mode_value = "fixed";
						else
							node._mode_value = value;

						populated_text_widget.inputEl.disabled = node._mode_value == 'populate';
					},
				get: () => {
						if(node._mode_value != undefined)
							return node._mode_value;
						else
							return 'populate';
					 }
			});

			const seed_widget = node.widgets.find((w) => w.name == 'seed');
			wildcard_seed_modes.set(node, mode_widget);
			for (const control of seed_widget?.linkedWidgets ?? []) {
				for (const hook of ['beforeQueued', 'afterQueued']) {
					const original = control[hook];
					if (typeof original !== 'function') continue;
					control[hook] = function (...args) {
						begin_seed_control_phase(hook);
						restore_seed_control(this);
						if (mode_widget.value !== 'fixed') return original.apply(this, args);
						const selected = this.value;
						try {
							this.value = 'fixed';
							return original.apply(this, args);
						} finally {
							this.value = selected;
						}
					};
				}
				control.tooltip = (control.tooltip ? control.tooltip + '\n' : '')
					+ 'Automatic seed changes are paused while wildcard mode is fixed.';
			}
		}

		if (node.comfyClass == "MaskPainter") {
			node.widgets[0].value = '#placeholder';

			Object.defineProperty(node, "images", {
				set: function(value) {
					node._images = value;
				},
				get: function() {
					const id = node.id+"";
					if(node.widgets[0].value != '#placeholder') {
						var need_invalidate = false;

						if(input_dirty.hasOwnProperty(id) && input_dirty[id]) {
							node.widgets[0].value = {...input_tracking[id][1]};
							input_dirty[id] = false;
							need_invalidate = true
							this._images = app.nodeOutputs[id].images;
						}

						let filename = app.nodeOutputs[id]['aux'][1][0]['filename'];
						let subfolder = app.nodeOutputs[id]['aux'][1][0]['subfolder'];
						let type = app.nodeOutputs[id]['aux'][1][0]['type'];

						let item =
							{
								image_hash: app.nodeOutputs[id]['aux'][0],
								forward_filename: app.nodeOutputs[id]['aux'][1][0]['filename'],
								forward_subfolder: app.nodeOutputs[id]['aux'][1][0]['subfolder'],
								forward_type: app.nodeOutputs[id]['aux'][1][0]['type']
							};

						if(node._images) {
							app.nodeOutputs[id].images = [{
									...node._images[0],
									...item
								}];

							node.widgets[0].value =
								{
									...node._images[0],
									...item
								};
						}
						else {
							app.nodeOutputs[id].images = [{
									...item
								}];

							node.widgets[0].value =
								{
									...item
								};
						}

						if(need_invalidate) {
							Promise.all(
								app.nodeOutputs[id].images.map((src) => {
									return new Promise((r) => {
										const img = new Image();
										img.onload = () => r(img);
										img.onerror = () => r(null);
										img.src = "/view?" + new URLSearchParams(src).toString();
									});
								})
							).then((imgs) => {
								this.imgs = imgs.filter(Boolean);
								this.setSizeForImage?.();
								app.graph.setDirtyCanvas(true);
							});

							app.nodeOutputs[id].images[0] = { ...node.widgets[0].value };
						}

						return app.nodeOutputs[id].images;
					}
					else {
						return node._images;
					}
				}
			});
		}
	}
});
