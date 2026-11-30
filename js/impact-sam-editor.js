import { app, ComfyApp } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { showsImage } from "./image-path.js";

const { ComfyDialog, $el } = window.comfyAPI?.ui ?? await import("../../scripts/ui.js");

const KIND_SETTING = "Impact.SAMDetector.Kind";
const MODEL_SETTING = "Impact.SAMDetector.Model";
const DEVICE_SETTING = "Impact.SAMDetector.Device";
const SAM_KINDS = { sam: "SAM", sam2: "SAM2", sam3: "SAM3" };
const FOLLOW_INI = { text: "impact-pack.ini", value: "ini" };
// the model setting while no model is chosen: a combo item needs a value, and no model file has this name
const NO_MODEL = "(none)";

// the models that the server lets the SAM Detector load, by kind, and the model of impact-pack.ini
let samModels = { models: { sam: [], sam2: [], sam3: [] }, ini: { model: "", cpu: false } };

async function loadSamModels() {
	const response = await api.fetchApi("/impact/sam/models");
	if (response.ok) samModels = await response.json();
}

function samModelOptions(model) {
	const kind = app.extensionManager.setting.get(KIND_SETTING);
	if (kind === "ini") return [{ text: `${samModels.ini.model} (impact-pack.ini)`, value: model }];
	const names = samModels.models[kind];
	const options = names.map(name => ({ text: name, value: name }));
	if (!names.includes(model)) {
		const text = model !== NO_MODEL ? `${model} (not in the model folders)` : names.length ? "Choose a model" : `No ${SAM_KINDS[kind]} model in the model folders`;
		options.unshift({ text, value: model });
	}
	return options;
}

let samGuideDialog = null;
let samWarningDialog = null;
let answerSamWarning = null;

// whether to load a SAM model beside the workflow that the server runs now
function confirmRunningWorkflow() {
	samWarningDialog ??= new ComfyDialog("div", [
		$el("button", { type: "button", textContent: "Load the model", onclick: () => answerSamWarning(true) }),
		$el("button", { type: "button", textContent: "Don't load now", onclick: () => answerSamWarning(false) }),
	]);
	samWarningDialog.element.style.zIndex = 9000;
	samWarningDialog.show($el("div", {
		style: { maxWidth: "520px", color: "var(--foreground)" },
		textContent: "A workflow is running. The SAM Detector has to load its SAM model, which uses memory beside the running workflow and may slow it down or make it fail. Load the SAM model now? If you don't, Detect asks again."
	}));
	return new Promise(resolve => {
		answerSamWarning = accepted => {
			samWarningDialog.close();
			resolve(accepted);
		};
	});
}

function showSamModelGuide(guide, sent) {
	const kind = SAM_KINDS[guide.kind];
	const code = text => $el("pre", { textContent: text, style: { whiteSpace: "pre-wrap", userSelect: "text", margin: "4px 0 8px" } });
	const reasons = {
		model_not_found: sent.sam_model_name === "auto" ? `The ${kind} model ${samModels.ini.model}, which sam_editor_model of impact-pack.ini names, is not in the model folders.`
			: sent.sam_model_name === NO_MODEL ? `No ${kind} model is chosen in Settings > Impact Pack > SAM Detector.`
			: `The ${kind} model ${sent.sam_model_name} is not in the model folders.`,
		no_model_of_kind: `There is no ${kind} model in the model folders.`,
		sam2_package_missing: "SAM2 needs the sam2 package, which is not installed.",
		sam3_unsupported: "This ComfyUI cannot run SAM3.",
	};
	const steps = [];
	if (guide.links) {
		steps.push([`Download the ${kind} model`, [
			$el("ul", guide.links.map(([text, url]) => $el("li", [$el("a", { href: url, target: "_blank", rel: "noopener noreferrer", textContent: text })]))),
			...(guide.names ? [$el("p", { textContent: "The SAM Detector takes a SAM2 model under one of these file names:" }), code(guide.names.join("\n"))] : []),
			...(guide.command ? [$el("p", { textContent: "Or run this in the ComfyUI directory. The file goes to models/checkpoints:" }), code(guide.command)] : []),
		]]);
	}
	const install = [];
	if (guide.folders) install.push($el("p", { textContent: "Put the model file in one of these folders, which this ComfyUI reads:" }), code(guide.folders.join("\n")));
	if (guide.install) install.push($el("p", { textContent: "Install the sam2 package with the Python of ComfyUI:" }), code(guide.install));
	if (guide.message) install.push(code(guide.message));
	if (guide.install || guide.message) install.push($el("p", { textContent: "Then restart ComfyUI, reload this page and open the SAM Detector again." }));
	else if (sent.sam_kind) install.push($el("p", { textContent: "Then close this guide, choose the file as SAM model in Settings > Impact Pack > SAM Detector, and open the SAM Detector again. ComfyUI does not need a restart." }));
	else install.push($el("p", { textContent: "Then open the SAM Detector again. ComfyUI does not need a restart." }));
	steps.push([guide.message ? "Update ComfyUI" : "Install", install]);

	samGuideDialog ??= new ComfyDialog("div", [$el("button", { type: "button", textContent: "Close", onclick: () => { samGuideDialog.close(); loadSamModels(); } })]);
	samGuideDialog.element.style.zIndex = 9000;
	samGuideDialog.show($el("div", { style: { maxWidth: "640px", textAlign: "left", color: "var(--foreground)" } }, [
		$el("h3", { textContent: `Download and install guide: ${kind} for the SAM Detector` }),
		...guide.missing.map(reason => $el("p", { textContent: reasons[reason] })),
		...steps.flatMap(([title, content], i) => [$el("h4", { textContent: `${i + 1}. ${title}` }), ...content]),
		$el("p", { textContent: "The SAM Detector uses the model chosen in Settings > Impact Pack > SAM Detector. While SAM kind and Device are impact-pack.ini, it uses sam_editor_model and sam_editor_cpu of impact-pack.ini." }),
	]));
}

function addClipspaceSamButton() {
	if (!ComfyApp.clipspace?.imgs?.length) return;
	const content = document.getElementById("clipspace_preview")?.closest(".comfy-modal-content");
	const selector = content?.querySelector("#clipspace_img_selector");
	if (selector) selector.value = String(ComfyApp.clipspace.selectedIndex);
	if (!content || content.querySelector("#impact-sam-clipspace")) return;
	const button = $el("button", {
		id: "impact-sam-clipspace",
		type: "button",
		textContent: "Impact SAM Detector",
		onclick: () => ImpactSamEditorDialog.getInstance().show()
	});
	content.insertBefore(button, content.lastElementChild);
}

function addMenuHandler(nodeType, cb) {
	const getOpts = nodeType.prototype.getExtraMenuOptions;
	nodeType.prototype.getExtraMenuOptions = function () {
		const r = getOpts.apply(this, arguments);
		cb.apply(this, arguments);
		return r;
	};
}

function dataURLToBlob(dataURL) {
	const parts = dataURL.split(';base64,');
	const contentType = parts[0].split(':')[1];
	const byteString = atob(parts[1]);
	const arrayBuffer = new ArrayBuffer(byteString.length);
	const uint8Array = new Uint8Array(arrayBuffer);
	for (let i = 0; i < byteString.length; i++) {
		uint8Array[i] = byteString.charCodeAt(i);
	}
	return new Blob([arrayBuffer], { type: contentType });
}

function loadedImageToBlob(image) {
	const canvas = document.createElement('canvas');

	canvas.width = image.width;
	canvas.height = image.height;

	const ctx = canvas.getContext('2d');

	ctx.drawImage(image, 0, 0);

	const dataURL = canvas.toDataURL('image/png', 1);
	const blob = dataURLToBlob(dataURL);

	return blob;
}

async function uploadMask(filepath, formData) {
	await api.fetchApi('/upload/mask', {
		method: 'POST',
		body: formData
	}).then(response => {}).catch(error => {
		console.error('Error:', error);
	});

	ComfyApp.clipspace.imgs[ComfyApp.clipspace['selectedIndex']] = new Image();
	ComfyApp.clipspace.imgs[ComfyApp.clipspace['selectedIndex']].src = `view?filename=${filepath.filename}&type=${filepath.type}`;

	ComfyApp.clipspace.images ??= [];
	ComfyApp.clipspace.images[ComfyApp.clipspace['selectedIndex']] = filepath;

	ComfyApp.clipspace_invalidate_handler?.();
}

class ImpactSamEditorDialog extends ComfyDialog {
	static instance = null;

	static getInstance() {
		if(!ImpactSamEditorDialog.instance) {
			ImpactSamEditorDialog.instance = new ImpactSamEditorDialog();
		}

		return ImpactSamEditorDialog.instance;
	}

	constructor() {
		super();
		this.element = $el("div.comfy-modal", { parent: document.body }, 
			[ $el("div.comfy-modal-content", 
				[...this.createButtons()]),
			]);
	}

	createButtons() {
		return [];
	}

	createButton(name, callback) {
		var button = document.createElement("button");
		button.innerText = name;
		button.addEventListener("click", callback);
		return button;
	}

	createLeftButton(name, callback) {
		var button = this.createButton(name, callback);
		button.style.cssFloat = "left";
		button.style.marginRight = "4px";
		return button;
	}

	createRightButton(name, callback) {
		var button = this.createButton(name, callback);
		button.style.cssFloat = "right";
		button.style.marginLeft = "4px";
		return button;
	}

	createLeftSlider(self, name, callback) {
		const divElement = document.createElement('div');
		divElement.id = "sam-confidence-slider";
		divElement.style.cssFloat = "left";
		divElement.style.fontFamily = "sans-serif";
		divElement.style.marginRight = "4px";
		divElement.style.color = "var(--input-text)";
		divElement.style.backgroundColor = "var(--comfy-input-bg)";
		divElement.style.borderRadius = "8px";
		divElement.style.borderColor = "var(--border-color)";
		divElement.style.borderStyle = "solid";
		divElement.style.fontSize = "15px";
		divElement.style.height = "21px";
		divElement.style.padding = "1px 6px";
		divElement.style.display = "flex";
		divElement.style.position = "relative";
		divElement.style.top = "2px";
		self.confidence_slider_input = document.createElement('input');
		self.confidence_slider_input.setAttribute('type', 'range');
		self.confidence_slider_input.setAttribute('min', '0');
		self.confidence_slider_input.setAttribute('max', '100');
		self.confidence_slider_input.setAttribute('value', '70');
		const labelElement = document.createElement("label");
		labelElement.textContent = name;

		divElement.appendChild(labelElement);
		divElement.appendChild(self.confidence_slider_input);

		self.confidence_slider_input.addEventListener("change", callback);

		return divElement;
	}

	async detect_and_invalidate_mask_canvas(self) {
		const mask_img = await self.detect(self);
		if(!mask_img)
			return;

		const canvas = self.maskCtx.canvas;
		const ctx = self.maskCtx;

		ctx.clearRect(0, 0, canvas.width, canvas.height);

		await new Promise((resolve, reject) => {
						self.mask_image = new Image();
						self.mask_image.onload = function() {
							ctx.drawImage(self.mask_image, 0, 0, canvas.width, canvas.height);
							resolve();
						};
						self.mask_image.onerror = reject;
						self.mask_image.src = mask_img.src;
				});
	}

	setlayout(imgCanvas, maskCanvas, pointsCanvas) {
		const self = this;

		var placeholder = document.createElement("div");
		placeholder.style.position = "relative";
		placeholder.style.height = "50px";

		var bottom_panel = document.createElement("div");
		bottom_panel.style.position = "absolute";
		bottom_panel.style.bottom = "0px";
		bottom_panel.style.left = "20px";
		bottom_panel.style.right = "20px";
		bottom_panel.style.height = "50px";

		var brush = document.createElement("div");
		brush.id = "sam-brush";
		brush.style.backgroundColor = "blue";
		brush.style.outline = "2px solid pink";
		brush.style.borderRadius = "50%";
		brush.style.MozBorderRadius = "50%";
		brush.style.WebkitBorderRadius = "50%";
		brush.style.position = "absolute";
		brush.style.zIndex = 100;
		brush.style.pointerEvents = "none";
		this.brush = brush;
		this.element.appendChild(imgCanvas);
		this.element.appendChild(maskCanvas);
		this.element.appendChild(pointsCanvas);
		this.element.appendChild(placeholder);
		this.element.appendChild(bottom_panel);
		document.body.appendChild(brush);
		this.brush_size = 5;

		var confidence_slider = this.createLeftSlider(self, "Confidence", (event) => {
			self.confidence = event.target.value;
		});

		var clearButton = this.createLeftButton("Clear", () => {
				self.maskCtx.clearRect(0, 0, self.maskCanvas.width, self.maskCanvas.height);
				self.pointsCtx.clearRect(0, 0, self.pointsCanvas.width, self.pointsCanvas.height);

				self.prompt_points = [];

				self.invalidatePointsCanvas(self);
			});

		var detectButton = this.createLeftButton("Detect", () => self.detect_and_invalidate_mask_canvas(self));
		
		var cancelButton = this.createRightButton("Cancel", () => {
				document.removeEventListener("mouseup", ImpactSamEditorDialog.handleMouseUp);
				document.removeEventListener("keydown", ImpactSamEditorDialog.handleKeyDown);
				self.close();
			});

		self.saveButton = this.createRightButton("Save", () => {
				document.removeEventListener("mouseup", ImpactSamEditorDialog.handleMouseUp);
				document.removeEventListener("keydown", ImpactSamEditorDialog.handleKeyDown);
				self.save(self);
			});

		var undoButton = this.createLeftButton("Undo", () => {
				if(self.prompt_points.length > 0) {
					self.prompt_points.pop();
					self.pointsCtx.clearRect(0, 0, self.pointsCanvas.width, self.pointsCanvas.height);
					self.invalidatePointsCanvas(self);
				}
			});

		bottom_panel.appendChild(clearButton);
		bottom_panel.appendChild(detectButton);
		bottom_panel.appendChild(self.saveButton);
		bottom_panel.appendChild(cancelButton);
		bottom_panel.appendChild(confidence_slider);
		bottom_panel.appendChild(undoButton);

		imgCanvas.style.position = "relative";
		imgCanvas.style.top = "200";
		imgCanvas.style.left = "0";

		maskCanvas.style.position = "absolute";
		maskCanvas.style.opacity = 0.5;
		pointsCanvas.style.position = "absolute";
	}

	async show() {
		const self = this;
		const index = ComfyApp.clipspace['selectedIndex'];
		const shown = ComfyApp.clipspace.imgs[index].src;
		const file = ComfyApp.clipspace.images?.[index];
		const target_image_path = file?.filename && !new URL(shown).searchParams.get("filename")
			? new URL(api.apiURL(`/view?${new URLSearchParams({ filename: file.filename, type: file.type ?? "", subfolder: file.subfolder ?? "" })}`), window.location.href).href
			: shown;
		const prepared = await this.load_sam(target_image_path);
		if(prepared === "guide") {
			// the guide opened in place of the editor: the node that opened it no longer waits for a mask
			ComfyApp.onClipspaceEditorClosed();
			return;
		}
		this.prepared = prepared === "ready";

		this.mask_image = null;
		self.prompt_points = [];

		this.message_box = $el("p", ["Please wait a moment while the SAM model and the image are being loaded."]);
		this.element.appendChild(this.message_box);

		if(self.imgCtx) {
			self.imgCtx.clearRect(0, 0, self.imageCanvas.width, self.imageCanvas.height);
		}

		if(!this.is_layout_created) {
			const imgCanvas = document.createElement('canvas');
			const maskCanvas = document.createElement('canvas');
			const pointsCanvas = document.createElement('canvas');

			imgCanvas.id = "imageCanvas";
			maskCanvas.id = "samEditorMaskCanvas";
			pointsCanvas.id = "pointsCanvas";

			this.setlayout(imgCanvas, maskCanvas, pointsCanvas);

			this.imgCanvas = imgCanvas;
			this.maskCanvas = maskCanvas;
			this.pointsCanvas = pointsCanvas;
			this.maskCtx = maskCanvas.getContext('2d');
			this.pointsCtx = pointsCanvas.getContext('2d');

			this.setEventHandler(pointsCanvas);
			this.is_layout_created = true;

			const self = this;
			const observer = new MutationObserver(function(mutations) {
			mutations.forEach(function(mutation) {
					if (mutation.type === 'attributes' && mutation.attributeName === 'style') {
						if(self.last_display_style && self.last_display_style != 'none' && self.element.style.display == 'none') {
							ComfyApp.onClipspaceEditorClosed();
						}

						self.last_display_style = self.element.style.display;
					}
				});
			});

			const config = { attributes: true };
			observer.observe(this.element, config);
		}

		document.addEventListener("keydown", ImpactSamEditorDialog.handleKeyDown);
		this.setImages(target_image_path, this.imgCanvas, this.pointsCanvas);

		if(ComfyApp.clipspace_return_node) {
			this.saveButton.innerText = "Save to node";
		}
		else {
			this.saveButton.innerText = "Save";
		}
		this.saveButton.disabled = true;

		this.element.style.display = "block";
		this.element.style.zIndex = 8888;
	}

	updateBrushPreview(self, event) {
		event.preventDefault();

		const centerX = event.pageX;
		const centerY = event.pageY;

		const brush = self.brush;

		brush.style.width = self.brush_size * 2 + "px";
		brush.style.height = self.brush_size * 2 + "px";
		brush.style.left = (centerX - self.brush_size) + "px";
		brush.style.top = (centerY - self.brush_size) + "px";
	}

	setImages(target_image_path, imgCanvas, pointsCanvas) {
		const imgCtx = imgCanvas.getContext('2d');
		const maskCtx = this.maskCtx;
		const maskCanvas = this.maskCanvas;

		const self = this;

		const orig_image = new Image();
		window.removeEventListener("resize", this.resizeHandler);
		this.resizeHandler = () => {
			imgCanvas.width = window.innerWidth - 250;
			imgCanvas.height = window.innerHeight - 200;

			let drawWidth = orig_image.width;
			let drawHeight = orig_image.height;

			if (orig_image.width > imgCanvas.width) {
				drawWidth = imgCanvas.width;
				drawHeight = (drawWidth / orig_image.width) * orig_image.height;
			}

			if (drawHeight > imgCanvas.height) {
				drawHeight = imgCanvas.height;
				drawWidth = (drawHeight / orig_image.height) * orig_image.width;
			}

			imgCtx.drawImage(orig_image, 0, 0, drawWidth, drawHeight);

			let w = (drawWidth * imgCanvas.clientWidth/imgCanvas.width) + "px";
			let h = (drawHeight * imgCanvas.clientHeight/imgCanvas.height) + "px";

			pointsCanvas.width = drawWidth * imgCanvas.clientWidth/imgCanvas.width;
			pointsCanvas.height = drawHeight * imgCanvas.clientHeight/imgCanvas.height;
			pointsCanvas.style.top = imgCanvas.offsetTop + "px";
			pointsCanvas.style.left = imgCanvas.offsetLeft + "px";

			maskCanvas.width = pointsCanvas.width;
			maskCanvas.height = pointsCanvas.height;
			maskCanvas.style.top = imgCanvas.offsetTop + "px";
			maskCanvas.style.left = imgCanvas.offsetLeft + "px";

			self.invalidateMaskCanvas(self);
			self.invalidatePointsCanvas(self);
		};
		window.addEventListener("resize", this.resizeHandler);

		orig_image.onload = () => self.onLoaded(self);
		const rgb_url = new URL(target_image_path);
		rgb_url.searchParams.delete('channel');
		rgb_url.searchParams.set('channel', 'rgb');
		orig_image.src = rgb_url;
		self.image = orig_image;
	}

	onLoaded(self) {
		if(self.message_box) {
			self.element.removeChild(self.message_box);
			self.message_box = null;
		}

		window.dispatchEvent(new Event('resize'));

		self.saveButton.disabled = false;
	}

	setEventHandler(targetCanvas) {
		targetCanvas.addEventListener("contextmenu", (event) => {
			event.preventDefault();
		});

		const self = this;
		targetCanvas.addEventListener('pointermove', (event) => this.updateBrushPreview(self,event));
		targetCanvas.addEventListener('pointerdown', (event) => this.handlePointerDown(self,event));
		targetCanvas.addEventListener('pointerover', (event) => { this.brush.style.display = "block"; });
		targetCanvas.addEventListener('pointerleave', (event) => { this.brush.style.display = "none"; });
	}

	static handleKeyDown(event) {
		const self = ImpactSamEditorDialog.instance;
		const brush = self.brush;
		if (event.key === '=') {
			brush.style.backgroundColor = "blue";
			brush.style.outline = "2px solid pink";
			self.is_positive_mode = true;
		} else if (event.key === '-') {
			brush.style.backgroundColor = "red";
			brush.style.outline = "2px solid skyblue";
			self.is_positive_mode = false;
		}
	}

	is_positive_mode = true;
	prompt_points = [];
	confidence = 70;

	invalidatePointsCanvas(self) {
		const ctx = self.pointsCtx;

		for (const i in self.prompt_points) {
			const [is_positive, x, y] = self.prompt_points[i];

			const scaledX = x * ctx.canvas.width / self.image.width;
			const scaledY = y * ctx.canvas.height / self.image.height;

			if(is_positive)
				ctx.fillStyle = "blue";
			else
				ctx.fillStyle = "red";
			ctx.beginPath();
			ctx.arc(scaledX, scaledY, 3, 0, 3 * Math.PI);
			ctx.fill();
		}
	}

	invalidateMaskCanvas(self) {
		if(self.mask_image) {
			self.maskCtx.clearRect(0, 0, self.maskCanvas.width, self.maskCanvas.height);
			self.maskCtx.drawImage(self.mask_image, 0, 0, self.maskCanvas.width, self.maskCanvas.height);
		}
	}

	async load_sam(url) {
		const parsedUrl = new URL(url);
		const searchParams = new URLSearchParams(parsedUrl.search);

		const filename = searchParams.get("filename") || "";
		const fileType = searchParams.get("type") || "";
		const subfolder = searchParams.get("subfolder") || "";

		const data = {
				sam_model_name: "auto",
				filename: filename,
				type: fileType,
				subfolder: subfolder
			};
		const kind = app.extensionManager.setting.get(KIND_SETTING);
		if(kind !== "ini")
			Object.assign(data, { sam_model_name: app.extensionManager.setting.get(MODEL_SETTING), sam_kind: kind });
		const device = app.extensionManager.setting.get(DEVICE_SETTING);
		if(device !== "ini")
			data.sam_editor_cpu = device === "cpu";

		this.prepare_data = data;
		return this.prepare();
	}

	// "ready", "guide" when the server answers with what to download and install for the model,
	// or "declined" when the user put off loading beside a running workflow
	async prepare(accepted = false) {
		const data = accepted ? { ...this.prepare_data, accept_running_workflow: true } : this.prepare_data;
		const [response] = await Promise.all([
			api.fetchApi('/sam/prepare', {
				method: 'POST',
				headers: { 'Content-Type': 'application/json' },
				body: JSON.stringify(data)
			}),
			loadSamModels()
		]);

		if(response.status === 409)
			return await confirmRunningWorkflow() ? this.prepare(true) : "declined";

		const guide = response.status === 400 ? await response.json().catch(() => null) : null;
		if(!guide?.missing)
			return "ready";
		showSamModelGuide(guide, this.prepare_data);
		return "guide";
	}

	async detect(self) {
		if(!self.prepared) {
			// the preparation was put off while a workflow ran: Detect asks again
			self.prepared = await self.prepare() === "ready";
			if(!self.prepared)
				return null;
		}

		const positive_points = [];
		const negative_points = [];

		for(const i in self.prompt_points) {
			const [is_positive, x, y] = self.prompt_points[i];
			const point = [x,y];
			if(is_positive) {
				positive_points.push(point);
			}
			else
				negative_points.push(point);
		}

		const data = {
			positive_points: positive_points,
			negative_points: negative_points,
			threshold: self.confidence/100
		};
		
		const response = await api.fetchApi('/sam/detect', {
			method: 'POST',
			headers: { 'Content-Type': 'image/png' },
			body: JSON.stringify(data)
		});

		if(!response.ok) {
			app.extensionManager.toast.add({
				severity: "warn",
				summary: "SAM Detector",
				detail: "Detect returned no mask. Place a point on the image, or see the server log if the SAM model failed to load.",
				life: 10000
			});
			return null;
		}

		const blob = await response.blob();
		const url = URL.createObjectURL(blob);

		return new Promise((resolve, reject) => {
			const image = new Image();
			image.onload = () => resolve(image);
			image.onerror = reject;
			image.src = url;
		});
	}

	handlePointerDown(self, event) {
		if ([0, 2, 5].includes(event.button)) {
			event.preventDefault();
			const x = event.offsetX || event.targetTouches[0].clientX - maskRect.left;
			const y = event.offsetY || event.targetTouches[0].clientY - maskRect.top;

			const originalX = x * self.image.width / self.pointsCanvas.clientWidth;
			const originalY = y * self.image.height / self.pointsCanvas.clientHeight;

			var point = null;
			if (event.button == 0) {
				point = [true, originalX, originalY];
			} else {
				point = [false, originalX, originalY];
			}

			self.prompt_points.push(point);

			self.invalidatePointsCanvas(self);
		}
	}

	async save(self) {
		if(!self.mask_image) {
			this.close();
			return;
		}

		const save_canvas = document.createElement('canvas');

		const save_ctx = save_canvas.getContext('2d', {willReadFrequently:true});
		save_canvas.width = self.mask_image.width;
		save_canvas.height = self.mask_image.height;

		save_ctx.drawImage(self.mask_image, 0, 0, save_canvas.width, save_canvas.height);

		const save_data = save_ctx.getImageData(0, 0, save_canvas.width, save_canvas.height);

		for (let i = 0; i < save_data.data.length; i += 4) {
			if(save_data.data[i]) {
				save_data.data[i+3] = 0;
			}
			else {
				save_data.data[i+3] = 255;
			}

			save_data.data[i] = 0;
			save_data.data[i+1] = 0;
			save_data.data[i+2] = 0;
		}

		save_ctx.globalCompositeOperation = 'source-over';
		save_ctx.putImageData(save_data, 0, 0);

		const formData = new FormData();
		const filename = "clipspace-mask-" + performance.now() + ".png";

		const item =
			{
				"filename": filename,
				"subfolder": "",
				"type": "temp",
			};

		if(ComfyApp.clipspace.widgets) {
			const index = ComfyApp.clipspace.widgets.findIndex(obj => obj.name === 'image');

			if(index >= 0)
				ComfyApp.clipspace.widgets[index].value = item;
		}

		const dataURL = save_canvas.toDataURL();
		const blob = dataURLToBlob(dataURL);

		let original_url = new URL(this.image.src);

		const original_ref = { filename: original_url.searchParams.get('filename') };

		let original_subfolder = original_url.searchParams.get("subfolder");
		if(original_subfolder)
			original_ref.subfolder = original_subfolder;

		let original_type = original_url.searchParams.get("type");
		if(original_type)
			original_ref.type = original_type;

		formData.append('image', blob, filename);
		formData.append('original_ref', JSON.stringify(original_ref));
		formData.append('type', "temp");

		await uploadMask(item, formData);
		ComfyApp.onClipspaceEditorSave();
		this.close();
	}
}

app.registerExtension({
	name: "Comfy.Impact.SAMEditor",
	settings: [
		{
			id: KIND_SETTING,
			category: ["Impact Pack", "SAM Detector", "Kind"],
			name: "SAM kind",
			tooltip: "The kind of SAM model that the SAM Detector uses. impact-pack.ini uses the model that sam_editor_model names there.",
			type: "combo",
			options: [FOLLOW_INI, ...Object.entries(SAM_KINDS).map(([value, text]) => ({ text, value }))],
			defaultValue: "ini",
			onChange: async (kind, previous) => {
				// the value given at registration is no change; a model of the kind before is replaced by one of this kind
				if(previous === undefined || kind === "ini")
					return;
				await loadSamModels();
				const names = samModels.models[kind];
				if(!names.includes(app.extensionManager.setting.get(MODEL_SETTING)))
					await app.extensionManager.setting.set(MODEL_SETTING, names[0] ?? NO_MODEL);
			}
		},
		{
			id: MODEL_SETTING,
			category: ["Impact Pack", "SAM Detector", "Model"],
			name: "SAM model",
			tooltip: "A model of the chosen kind in the sams model folders, or for SAM3 also in the checkpoints folders. SAM2 takes only the file names that SAMLoader (Impact) knows.",
			type: "combo",
			options: samModelOptions,
			defaultValue: NO_MODEL
		},
		{
			id: DEVICE_SETTING,
			category: ["Impact Pack", "SAM Detector", "Device"],
			name: "Device",
			tooltip: "Where a SAM or SAM2 model runs in the SAM Detector. A SAM3 model runs on ComfyUI's device. impact-pack.ini uses sam_editor_cpu there.",
			type: "combo",
			options: [FOLLOW_INI, { text: "ComfyUI's device", value: "comfy" }, { text: "CPU", value: "cpu" }],
			defaultValue: "ini"
		}
	],
	setup(app) {
		loadSamModels();
		const openClipspace = app.openClipspace;
		let invalidate;
		const invalidateClipspace = function (...args) {
			const result = invalidate?.apply(this, args);
			addClipspaceSamButton();
			return result;
		};
		app.openClipspace = function (...args) {
			const result = openClipspace.apply(this, args);
			// The core dialog installs its invalidation callback on the first open.
			if (!invalidate && ComfyApp.clipspace_invalidate_handler) {
				invalidate = ComfyApp.clipspace_invalidate_handler;
				ComfyApp.clipspace_invalidate_handler = invalidateClipspace;
			}
			addClipspaceSamButton();
			return result;
		};
	},

	async beforeRegisterNodeDef(nodeType, nodeData, app) {
		if (Array.isArray(nodeData.output) && (nodeData.output.includes("MASK") || nodeData.output.includes("IMAGE"))) {
			addMenuHandler(nodeType, function (_, options) {
				options.unshift({
					content: "Open in SAM Detector",
					callback: () => {
						if (!showsImage(this)) {
							app.extensionManager.toast.add({
								severity: "warn",
								summary: "SAM Detector",
								detail: "This node shows no image for the SAM Detector to open. A node with a preview shows its image after the node itself has been executed. If a run left it empty, the run did not reach it: check its input connection, a bypass, or a switch that routes around it.",
								life: 10000
							});
							return;
						}
						ComfyApp.copyToClipspace(this);
						ComfyApp.clipspace_return_node = this;

						let dlg = ImpactSamEditorDialog.getInstance();
						dlg.show();
					},
				});
			});
		}
	}
});

