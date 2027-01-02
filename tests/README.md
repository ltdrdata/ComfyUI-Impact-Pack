# Wildcard System Test Suite

Comprehensive test suite for ComfyUI Impact Pack wildcard system.

## Node unit tests

Use Node 24 for all `tests/*.test.mjs` suites, including the VM-based seed-control,
legacy SAM and connection-type tests. The validated runtime is Node 24.12.0;
local Node 20.19.5 intermittently exited with SIGSEGV before assertions.
Run from the repository root:

```bash
node --experimental-vm-modules --test tests/*.test.mjs
```

## Standalone regression tests

Preview Bridge registration, cache ownership and latent-mask checks use the real
ComfyUI environment, separately from the wildcard stubs:

```bash
PYTHONPATH=/path/to/ComfyUI:$PWD/modules python -m pytest tests/test_preview_bridge_result.py tests/test_preview_bridge_alpha.py -q
```

`tests/preview_bridge.test.mjs` loads the shipped extension with controlled API
and native-widget bindings. It checks submission ordering, late results, native
filenames, registration failures, reconnection, restoration races and the retained
ImageReceiver behavior.
Backend cases distinguish absent, cleared, partial and full latent masks across
reuse, restoration and incoming `noise_mask` paths, with blocking enabled and
disabled. Raw clipspace API references also cover changed input sizes, every
restoration policy, saved clears and missing files. File registration checks
input-directory containment, configured symlinks, traversal, working-directory
shadows and correct preview metadata for input-root and nested files. HTTP cases
run the real registration handlers with aiohttp's test client: input/output/temp
paths reject escapes before reading and keep configured symlinks usable by both
Bridges. Only unused PromptServer route/onprompt registration is substituted.
`tests/test_preview_bridge_alpha.py` drives PreviewBridge through every three-step
sequence of same, recomputed, changed and resized inputs and painted and cleared
masks, for RGB and RGBA inputs with `alpha_as_mask` disabled and enabled, and lists
the outcome where the option meets `restore_mask` and the mask editor. While the
option is off the preview must show the transparency over a checkerboard and the
image output must be the input, with the paint layer the editor saved laid over it. The
picture the node shows as soon as the option is switched must be the one the next run
writes, and there must be none where that run leaves the node's file as it is. Each case
runs with the reference an API client keeps sending and with the one the browser
sends after the node displays a file.
`tests/test_e2e_preview_bridge.py` checks actual editor saves and downstream
pixels, three unedited queues and empty-mask blocking. Its legacy SAM cases require `IMPACT_E2E_SAM_IMAGE`, SAM ViT-B and
`vae-ft-mse-840000-ema-pruned.safetensors`; other Bridge cases need no weights.
Only those SAM cases compute on the GPU. The other Bridge cases, the widget catalog and
the Bridge unit tests run on the CPU; `docs/E2E_TEST_STRATEGY.md` shows how to run
the Chrome cases side by side on servers started with `--cpu`.
Server-restart cases additionally require `IMPACT_E2E_RESTART_COMMAND`: a command
that restarts only the isolated test server and returns after it is ready. The
browser tab stays open; the tests wait for the real `reconnected` event and check
three further queues. Without the command these four cases are skipped. Never
point this command at a shared interactive server.
See `docs/E2E_TEST_STRATEGY.md` for the isolated-server setup.

From the `tests/` directory, run `python3 -m pytest`.
Install dependencies with `python3 -m pip install -r tests/requirements.txt`
from the repository root. This runs configuration, populate, and strict
encoding and LoRA wildcard source checks without starting ComfyUI. Seed regressions cover negative seeds,
existing outputs, and shared RNG isolation during success, failure, and concurrent
execution. The configuration keeps pytest from
importing the extension's server-initializing `__init__.py`.
Circular-reference tests use `pytest-timeout` to stop after five seconds.

SAM mask regressions use real ComfyUI/Impact code with controlled predictions.
Use ComfyUI's Python dependencies and set `IMPACT_COMFY_ROOT` explicitly; no
weights, GPU or server are needed. Run separately from stubbed wildcard tests:

```bash
IMPACT_COMFY_ROOT=/path/to/ComfyUI python -m pytest tests/test_sam_masks.py tests/test_mask_to_segs.py -v
```

They check detection grouping, threshold/fallback rules, combined pixels,
empty predictions, hint layouts, downstream masks and device cleanup.
`SAMDetector (points)` must give the mask that `mask-points` gives for the same
points, one mask for each image of a batch, an empty mask without points, and an
error with a right example for text that is no list of points.

From the Impact Pack root, select the files explicitly:
`python3 -m pytest tests/wildcards/test_config.py tests/wildcards/test_populate_regression.py tests/wildcards/test_seed_regression.py tests/wildcards/test_wildcard_encoding_strict.py tests/wildcards/test_lora_wildcard_source.py`.

Both suites also run directly with `python3 tests/wildcards/test_populate_regression.py`
and `python3 tests/wildcards/test_wildcard_encoding_strict.py`; both delegate
to pytest with the same configuration.
The three TXT encoding fixtures in `tests/wildcards/samples/` are included
in the repository. The older server-dependent suites below are run separately.

## Mask-to-SEGS regression tests

Run separately from the stubbed wildcard tests, using a real ComfyUI installation
on CPU without models. Use its Python environment with the Impact Pack dependencies
and `tests/requirements.txt` installed; `IMPACT_COMFY_ROOT` points to the directory
containing ComfyUI's `nodes.py` and `comfy/`:

```bash
IMPACT_COMFY_ROOT=/path/to/ComfyUI python -m pytest tests/test_mask_to_segs.py -v
```

Checks cover finite out-of-range values before contour quantization, bicubic
overshoot, adjacent values at the quantization threshold, mixed ranges in every
batch, input immutability, and existing combined behavior.
Tutorial-derived cases also cover holes and nested regions, bbox/contour fill,
expanded edge crops, `drop_size` boundaries, disconnected combined regions and
the mask-list consumer's image coordinates.
Only unused server registration is substituted, using pytest's scoped
monkeypatch cleanup. `tests/test_e2e_mask_to_segs.py` separately executes the bicubic
workflow in Chrome, compares preview pixels with an explicit core-node clamp,
and checks native saved widget names/order/values in both restoration modes.
After reload it changes the resize factor through the UI, verifies the changed
prompt and uncached execution path, and checks new filenames, dimensions and pixels.
See [E2E setup and commands](../docs/E2E_TEST_STRATEGY.md) for the isolated CPU
server, Playwright/Chrome requirements, and catalog sample configuration.

`tests/test_e2e_mask_tutorials.py` separately loads the original tutorial PNG/JSON
files, checks their saved controls, exports and reloads them under both restoration
modes. Set `IMPACT_TUTORIALS_DIR` to the `ComfyUI-extension-tutorials` checkout.
This loading test needs no referenced media or models and performs no inference.
Missing required environment variables fail with setup guidance; they do not
silently skip an explicitly requested regression suite.

## AnimateDiff tensor assembly

Run separately from the wildcard suite, whose dependency stubs conflict with
the real ComfyUI imports used here:

```bash
COMFYUI_ROOT=/path/to/ComfyUI python -m pytest tests/test_animatediff_assembly.py -v
```

Checks preserve tensors, pixels, dtype, frame order, hooks and tutorial node
paths while bounding mask/latent concatenation allocations before sampling.
Learned-model operations and HTTP registration are controlled; no model weights,
GPU or server are required, and full AnimateDiff inference is not tested.
`Detailer For Video (SEGS/pipe)` also runs the real sampling with an exact denoiser: the sampler
of its hook must draw every region of every frame, alone, joined with the CoreML, Preview and
VariationNoise hooks, and in the steps of the refiner. `sampler_name` must then change nothing,
and a hook without a sampler must leave the frames as they are without a hook.
With a refiner, an SDE sampler in the hook must draw the same frames as that sampler in
`sampler_name`, here and in `Detailer (SEGS/pipe)`, so that the refiner does not add the noise
of the first steps again. Without a refiner, or with one that gets no step, it must draw what the
sampler itself draws. A sampler function or class of another pack must be called as it is given.

Against an isolated server, run
`IMPACT_TUTORIALS_DIR=/path/to/ComfyUI-extension-tutorials python tests/e2e_animatediff_tutorials.py --base-url http://127.0.0.1:18188 --artifacts /tmp/impact-animatediff-tutorials`
for four original PNGs and native JSON export/reload in both widget restoration
modes. Also run the catalog suite with its trusted fixtures and Full Cache setup
from [E2E setup and artifacts](../docs/E2E_TEST_STRATEGY.md); these browser checks
validate widget names/order/values, not inference.

## SEGS lists through Decompose and Assemble

```bash
IMPACT_COMFY_ROOT=/path/to/ComfyUI python -m pytest tests/test_assemble_segs_list.py -v
```

The suite runs the nodes through ComfyUI's own list handling. A list of SEGS given to
Decompose (SEGS list) must come back from Assemble (SEGS list) as the same list, including SEGS
without elements, SEGS of different sizes and the same SEGS given twice. Elements that were
edited, read, copied or filtered in between return to their own SEGS, also when the Decompose
node has run again in the meantime, as it does after a cache dropped its result. Elements of
none of the given headers go into one SEGS with a warning. Decompose (SEGS) and Assemble (SEGS)
must be as they were. Dilate Mask (SEG_ELT) must run on its `seg_elt` input and change the mask
only.

## Details sampled in parts

```bash
IMPACT_COMFY_ROOT=/path/to/ComfyUI python -m pytest tests/test_segs_ksampler_advanced.py -v
```

The model is a small function on the CPU. `Prepare SEGS for Sampling`, one `KSampler (Advanced/SEGS)` and `SEGSPaste` must detail what
`SEGSDetailer` and `SEGSPaste` detail, under a hard mask and under a feathered one: bit for bit where the area is scaled, for the bbox, for
the crop region and stopped by `max_size`, and within the 8 bits that `SEGSDetailer` cuts its picture to where the area keeps its size. A
SEG that is prepared must carry its scaled picture, the latent of that picture and, with `noise_mask`, the mask of the SEG, feathered by
`noise_mask_feather`, with that feather beside it; a SEG with an empty mask, and one that is large enough without `force_inpaint`, must
carry a latent without samples and pass the sampler as it is. `resolutions` must give each SEG the crop region and the size that the
Sampling Size hook gives, and must be the one advanced input of the node. The node must take SEGS that were made for a picture of another
size, must cut a crop region that reaches outside the image to the image, whatever the size of its picture, and the picture that a SEG has
in the place of its area of the image. A SEG that is left out of the sampling must stay as it came, also with `resolutions`; with them the
picture of a SEG must stay in its place in the grown crop region, with the image of each of its frames around it and the channels that both
have, the mask of each frame of a SEG must stay in its place, SEGS that were sampled must be prepared again with their sampled pictures, and
a ControlNet that a SEG got before must be cut out again for the new crop region, its control image and its attention mask: a ControlNet of
`ControlNetApply (SEGS)` and of the deprecated node, alone, behind another ControlNet and behind an IPAdapter, of SEGS that were made for a
picture of another size as well, and in `Apply Crop Region Hook (SEGS)` too. Such a ControlNet must keep its strength, its steps, its
preprocessor and its VAE, the wrapper that the SEGS came with must stay as it was, and a wrapper of another pack must stay with its SEG as
it is and be taken to read the picture. The sampler must say that SEGS are not prepared, SEGS of this pack and of the seven fields of
another pack, before it samples any.

One `KSampler (Advanced/SEGS)` must sample the steps that `KSampler (Advanced)` of ComfyUI samples with `euler`, `dpmpp_2m` and
`euler_ancestral`, whatever its scheduler, steps and cfg are. Nodes in a row with one model and `euler` must sample, under a hard noise
mask and under a feathered one with Differential Diffusion, what one node samples, wherever the row is cut, and leave the area outside a
hard mask as it was; the frames of a batch likewise. A feathered mask of `Prepare SEGS for Sampling` must be sampled with Differential
Diffusion in every node of a row. Two models in a row with one seed and one schedule must sample what a Detailer samples with a refiner,
with `euler` and with the dpmpp SDE samplers, and `dpmpp_sde` must draw in nodes with one seed the noise that it draws in one node. A
node that goes on must add no noise whatever step it starts at, must draw the noise of its steps from its own seed as
`KSampler (Advanced)` does, must keep what the noise mask of its own latent keeps, and its mask function must be told the sigma that the
sampling began at, whatever its own schedule is: nodes that have parts of the sigmas as their own schedules, the first sigmas as well as
the rest, must sample under a feathered mask what one node samples, and a node with the first sigmas alone must tell its mask function
that the sampling goes on to the end when it leaves noise, and ends with its own sigmas when it leaves none. A latent with leftover
noise must go on the same way each time and must not be changed by the node that goes on with it. A latent of another sampler, and one
that was resized in between, must go on as in `KSampler (Advanced)`; `add_noise` must begin a new sampling on any latent, and give an
empty latent the channels of the model; a node without a step to sample must return the latent as it got it. A sampler without a sampler
function must go on from what the part before it returned under the mask of each frame of a video latent, in a row of nodes and in the
refiner of a Detailer. `noise_opt`, `sampler_opt` and `scheduler_func_opt` must take the place of the widgets, the noise of `noise_opt`
and not its seed alone, `noise_opt` must not be read by a node that adds no noise, and the node must say that `steps` is ignored when
sigmas are given.

A node that ends must decode the latents into the pictures of the SEGS, and one that leaves noise must keep the pictures. The
conditioning must be cropped to the area of each SEG, also of a picture that is not square, with ControlNets shared by positive and
negative, and the IPAdapter of a SEG must be applied to the model of its latent. A mask of the conditioning in another shape than the
picture must be cropped by the ratio of each side, in `Detailer (SEGS)` and `SEGSDetailer` as well. A placeholder for the negative must
be passed on, also by `SEGSDetailer` and `Upscaler (SEGS)`, and a ControlNet of `ControlNetApply (SEGS)` must then be applied to the
positive alone, in `Detailer (SEGS)` and `SEGSDetailer` as well. A ControlNet of a SEG must read the scaled picture and the noise mask
of the SEG, with the mask of each frame, and must need no picture when it has one of its own.

SEGS that are prepared with other settings must be joined by `SEGS Concat` and sampled as each alone, and `SEGS Filter (label)` must pass
the SEGs that it was given. `From SEG_ELT` must return the latent of a SEG that is to be sampled and none of another, and `Edit SEG_ELT`
must give a SEG another latent, keep the latent of a SEG that it changes otherwise, drop it with another picture or crop region unless it is
given one, keep it with the picture and the crop region that the SEG has, make the noise mask again of another mask, also of a latent that
it is given, and take a SEG that has a picture. A latent without a noise mask that it is given must keep the noise mask that the latent of
the SEG has, one of `Prepare SEGS for Sampling` or one of `Set Latent Noise Mask`, a noise mask that `Set Latent Noise Mask` gave a latent,
the prepared latent as well, must stay, take no feather and get no Differential Diffusion, and a mask that comes back as `From SEG_ELT` gave
it, also one with a dimension of one frame as `SEGS Merge` makes it, must leave a noise mask that another node gave the given latent, and a
mask that is linked must make the prepared noise mask of the given latent again of it, of the latent of another SEG as well. A SEG without a
picture that got its latent there must be sampled, and a ControlNet that reads its picture, also behind an IPAdapter, and `inpaint_model`,
must say that it has none before any SEG is sampled. A node that changes the mask, the bbox or the ControlNet of a SEG must keep its latent,
also between two samplers, and the noise mask must follow the mask: a mask that is changed after the SEGS are prepared must be sampled as
one that is changed before, and one that is changed between two samplers must be what the second keeps. A node that gives a SEG another
picture or crop region must drop the latent, `SEGSDetailer` among them, and `Set Default Image for SEGS` without `override` must pass a SEG
that has a picture as it is. `SEGSPreview` and `Picker (SEGS)` must take SEGS whose pictures are scaled, of an area that is not square as
well, and `Picker (SEGS)` a mask with a dimension of one frame, and a SEG without a picture when it has no fallback image. A second detail
of sampled SEGS must be scaled from their areas: `Prepare SEGS for Sampling` must give the size that it gave before, and `SEGSDetailer` and
`SEGSDetailer For Video (SEGS/pipe)` must detail the scaled picture as they detail it at the size of its area. `inpaint_model` must give the
cropped conditioning of each SEG, with its ControlNet, the scaled picture, grey under the noise mask, and that mask. The IPAdapter of a SEG
with a feathered mask must get the model with Differential Diffusion, and a VAE that decodes to five dimensions, the frames of a video or a
dimension of one frame for each picture, must give the SEG the pictures that a VAE of four dimensions gives it. `SEGSPaste` must paste the
picture of a crop region that reaches outside the image in its place, one that was cut at the edge of the image and one of the whole crop
region, and must leave the frames that a SEG has no picture for and say so, and say nothing of a SEG with more frames. `SEGSPaste` must
bring a picture back to the size of its area, frame by frame, and paste a picture of that size as it is. `Decompose (SEGS list)` must take a
SEG of the seven fields of another pack and keep the latent of a prepared one.

## Image list batching

Run the real tensor and API compatibility checks separately from the wildcard stubs:

```bash
IMPACT_COMFY_ROOT=/path/to/ComfyUI python -m pytest tests/test_image_list_batch.py -v
```

The suite bounds concatenation allocations for matching image sizes, including
3D frames, 4D batches, mixed ranks and unequal sub-batch lengths. It checks all four
3D/4D input pairings on CPU and available CUDA, including batch counts, pixels,
frame order and input immutability. All four pairings also cover mismatched image
sizes, preserving the first image's size, center cropping and Lanczos pixels from
Main. Empty lists must block downstream execution through ComfyUI's output
handling and recover when images arrive. Other cases cover channels, dtype
promotion, mixed devices and existing API inputs.
Against an isolated server, `python -m pytest tests/test_e2e_image_list_batch.py -v`
checks displayed pixels and native Export/reload in both restoration modes, then
edits an input and checks fresh output. Empty-list scenarios also check that an
independent output still executes and that connecting an image restores the blocked
preview. Server setup follows the E2E guide below.

## Calls into ComfyUI's own nodes

```bash
IMPACT_COMFY_ROOT=/path/to/ComfyUI python -m pytest tests/test_core_node_calls.py -v
```

The suite calls the node classes of the ComfyUI under test the way the pack does: every
scheduler the pack adds (`AYS`, `GITS`, `LTXV`, `OSS`), the scheduler function of
`GITSSchedulerFuncProvider`, and the masked latent composite, also where the refiner and
the recovery step of an SDE sampler use it.
A core node converted to the V3 schema runs in `execute`, and the method it had before
may be gone. Run it after updating ComfyUI.

## Schedule hooks of the tiled upscaler

```bash
IMPACT_COMFY_ROOT=/path/to/ComfyUI python -m pytest tests/test_tiled_upscaler_schedule_hooks.py -v
```

Iterative Upscale of three iterations with `PixelTiledKSampleUpscaler` and with `PixelKSampleUpscaler`: the steps, cfg and
denoise that the sampler gets in each iteration follow the denoise, cfg and steps schedule hooks, also two of them
combined. Without a hook the tiled upscaler samples every iteration with the values as set. The upscale is replaced by a
stand-in that keeps the size, and the sampling by recorders.

## Sampler clones

```bash
IMPACT_COMFY_ROOT=/path/to/ComfyUI python -m pytest tests/test_sampler_clone.py -v
```

A `KSAMPLER_ADVANCED` cloned with other conditionings, as the Inspire Pack's
`RemoveControlNetFromRegionalPrompts` clones the sampler of each regional prompt, keeps
its sampler options, sigma factor and scheduler func, and samples with them.

## Sigmas of another node

```bash
IMPACT_COMFY_ROOT=/path/to/ComfyUI python -m pytest tests/test_given_sigmas.py tests/test_prompt_as_run.py -v
```

`KSampler (pipe)`, `KSamplerProvider`, a Detailer, `KSampler (advanced/pipe)` and both Regional Samplers sample with the
sigmas that `SIGMAS Scheduler Func Provider` gives them. Only the call that runs the model is replaced; it notes the sigmas.
`denoise` must take the last steps of the given sigmas and `start_at_step` and `end_at_step` must count in them, whatever
`steps` is, and the sigmas of a scheduler must sample as that scheduler of the node does. A denoise too small for one step
must give the latent back. The warning must appear in the log and on the node, once in a run, also when a hook gives each pass
another denoise. A sampler or an upscaler that a provider node makes must warn on the provider, which has the `steps`, and not on
the node that samples with it. A sampler that counts another number of steps than the sigmas have must get a warning. `GITSScheduler Func Provider`
and a node without a scheduler function must sample as many steps as `steps` says, without a warning.

The warning is one of the marks that `js/switch-none.js` draws on a node. `tests/switch_none.test.mjs` checks them with Nodes 2.0 and on the
classic canvas: where the frame and the bubble stand, that a node carries one mark with each different text once, and that a
mark belongs to the workflow that was queued. A warning, or the None of a Switch, that arrives while another workflow is shown
must mark nothing there and must show when the workflow that ran is shown again. What a node told is kept for a later prompt that
takes the node from the cache, under what went into the node, as the cache of the server keeps its result: the type and the
values of the node and of every node before it. So a copy of the workflow gets the mark, a node with other inputs under the same
id does not, and with two prompts in flight, or on a server that keeps older results, each prompt gets what belongs to its own
inputs. What went into a node is what the server ran, which is not what the page queued when a handler changed the prompt on
its way in, as the pack does for a wildcard node. So the page asks the server of each prompt, once, with `GET /impact/prompt/{id}`,
and handles a message when it has the answer, in the order in which the messages arrived. The server of these tests holds the
prompts by their id, can change one as a handler does, can hold an answer back, and can fail a request: a request that fails
must not stop the messages of the prompts after it. A node that begins to run, and one that is
finished, are told as the server tells them: `progress_state` with every node of the prompt that is no longer pending, and for a
node that begins to run also `executing`, which reaches the page with the node alone. A node
that is finished without having run was taken from the cache after the start of its prompt and must get its mark too. A message
of a prompt that the server does not know must mark nothing. A mark must be on the node that has its id now: an undo, and a
tab that comes back, make new objects of the nodes. The page must let go of the graph of a prompt when the prompt has ended.
`tests/test_prompt_as_run.py` checks that request against the queue of ComfyUI: a prompt that runs and one that has ended give
the graph that the handler of the pack made of what was sent, with the id of the workflow.
`tests/test_e2e_node_marks.py` checks the same in Chrome in both renderers, with a warning that needs no model: for the other
workflow it opens a second tab while `ImpactSleep` holds the run. It also queues a prompt as a script without a client id does,
which must mark nothing in the page and must leave what the page keeps of its own nodes, loads the page anew during a run,
with a warning and with the None of a Switch, puts the warned node behind a wildcard node whose seed changes, and puts an
equal node into the same graph.
`tests/test_pixelwise_mask_shapes.py` and `tests/test_switch_none.py` check what the server sends: the event names its node and
its prompt, and nothing is sent for a prompt without a client.

## Control Bridge in subgraphs and loops

```bash
IMPACT_COMFY_ROOT=/path/to/ComfyUI python -m pytest tests/test_control_bridge.py -v
```

`Control Bridge` with Mute or Bypass finds the nodes behind it in the workflow that Chrome
sent with the prompt, `tests/workflows/control-bridge/`: in the same subgraph, behind the
subgraph node when the bridge is the last node of one or two subgraphs, behind the right
one of two uses of a subgraph, behind a reroute, and for the copy of the bridge that a
loop makes. A bridge that nothing follows passes its value.
With a running test server, `IMPACT_E2E_BASE_URL=http://127.0.0.1:18188 python3 -m pytest tests/test_e2e_control_bridge.py`
loads two of these workflows in Chrome and clicks Run: the page bypasses the node behind
the bridge and queues the workflow again without it. It also builds a bridge with Stop
between two nodes: while the bridge is not active, the node before it does not run.

## Values given to a node

```bash
IMPACT_COMFY_ROOT=/path/to/ComfyUI python -m pytest tests/test_node_inputs.py -v
```

A node leaves the values it was given as they were: `TwoSamplersForMask` samples with a
noise mask of its own on a copy of the latent, and `StringListToString` does not rewrite
its separator. ComfyUI hands a value, from its cache, to every other node that reads the
same output, in later prompts too. `FaceDetailer` takes the default prompt it sets on a
detector off again when the detection fails.

`python -m pytest tests/test_concat_conditionings.py -v`, with the same variable, runs
`ConcatConditionings` with one conditioning and with more.

## Preview window of a Detailer

```bash
IMPACT_COMFY_ROOT=/path/to/ComfyUI python -m pytest tests/test_detailer_preview_window.py -v
```

The option `Impact: Preview in a window` is a property of the node in the workflow. The
prompt handler gives it to the node of the prompt, also for a node in one or two
subgraphs, and leaves a prompt without a workflow as it is. While such a node samples,
its preview is sent with a display ID that no node has; any other node, and a page that
cannot place a preview by its node, get the preview of ComfyUI.
With a test server that can sample,
`IMPACT_E2E_BASE_URL=http://127.0.0.1:18188 IMPACT_E2E_CHECKPOINT=<an SD1.5 checkpoint> python -m pytest tests/test_e2e_detailer_preview_window.py`
presses the button in Chrome and clicks Run, with canvas nodes and with Vue nodes: the
node shows no preview and keeps its height and its wildcard box, and the window gets one
preview for each step. It drags the window, exports and reloads the workflow, runs two
Detailers with a window each, selects a window and its node together, and runs a
Detailer inside a subgraph. It then runs every Detailer node of the pack once without
the option and once with it. `FaceDetailer` and `FaceDetailerPipe` need the Impact
Subpack on the server and `IMPACT_E2E_FACE_DETECTOR`, the name of a face detector such as
`bbox/face_yolov8m.pt`.

## Chrome UI E2E

`python3 tests/e2e_wildcards.py` creates and connects nodes, edits widgets,
clicks Run, and checks the displayed results. `python3 tests/e2e_dd_compat.py`
imports a prepared Detailer workflow through the UI and clicks Run to verify
inference and image previews. Both default to headless Google Chrome; add
`--headed` to watch the browser on a machine with a display.

See [E2E setup and artifacts](../docs/E2E_TEST_STRATEGY.md). These scripts need
a running test server and are separate from the curl-based API integration tests.

Wildcard seed-control unit tests load the real extension with core-hook spies.
Use the runtime specified in [Node unit tests](#node-unit-tests).
They check policy selection, argument/return forwarding and error cleanup without
reimplementing core seed arithmetic. Promoted controls also check per-instance
modes, nested bindings, native projection identity, graceful fallback when subgraph
APIs are unavailable, and policy restoration before serialization or after an error:

```bash
node --experimental-vm-modules --test tests/wildcard_seed_control.test.mjs
```

Chrome cache and original-PNG cases check actual seed updates, cache reuse, linked
providers and native widget restoration in both modes. Fixed-mode cases cover
increment/decrement/randomize under both before/after timing, manual seed/text edits,
and resuming automatic increments after leaving fixed. Edge cases check changing
the policy while fixed, preserving it through native reload and resuming decrement;
an upstream seed changing despite the node's fixed mode; and three prompts submitted
by one Run click without automatic seed changes or repeated downstream execution.
Promoted-seed cases run three fixed queues per scenario, including nested subgraphs,
contrasting host/interior modes and both native restoration modes. Direct-node transitions
assert the actual POSTed seed, since backend history can normalize it after population.
Native promoted widgets retain core identity and bookkeeping. These cases cover
fixed queues and manual invalidation; the frontend's populate/before projection
recreation behavior belongs in a separate core reproducer, not this fix's tests.

Fixed also pauses automatic variation of choices in `populated_text`, even if the
selected policy is randomize. Use populate with the expression in `wildcard_text`
for automatic variation. Manual and upstream inputs retain their cache semantics:
seed-dependent text follows seed changes, while constant text can reuse cached
output. Inspire GlobalSeed remains an independent upstream control.

Run the Chrome checks against an isolated server:

```bash
python3 -m pytest tests/test_e2e_wildcard_cache.py -v
python3 -m pytest tests/test_e2e_wildcard_tutorials.py -k native -v
```

`tests/wildcard_folder_list.test.mjs` checks the `Select to add Wildcard` list of
every node that has it: Nodes 2.0 gets the wildcards as file paths, the canvas and a
frontend before 1.61.3 get their names, and a pick adds `__name__` to the text in each.
`python3 -m pytest tests/test_e2e_wildcard_folder_list.py` opens the list in Chrome
with both renderers, enters and leaves a folder, and picks the same wildcard twice.

Run CPU hook/cache checks and real SD1.5 conditioning/LoRA comparisons separately:

```bash
python3 tests/integration_wildcard_cache.py --comfy-root /path/to/ComfyUI
python3 tests/integration_wildcard_cache_tensors.py --comfy-root /path/to/ComfyUI
```

The [E2E guide](../docs/E2E_TEST_STRATEGY.md) lists model overrides, pinned tutorial
assets, the Inspire/SDXL tensor script and the original LBW sampling comparison.

SAM execution and original tutorial suites check real ViT-B masks, downstream
consumers and native widget restoration in both modes. The detector PNG executes;
the Mask Pointer JSON covers loading only because its painted mask is absent.
See the linked E2E guide for assets, environment variables and commands.

`python3 -m pytest tests/test_e2e_legacy_sam.py -v` checks the legacy SAM menu
and Clipspace button without importing the removed `ClipspaceDialog` module.
Set `IMPACT_E2E_SAM_IMAGE` and install the configured SAM model to include real
detection, repeated saving/pasting, RGB preservation, and native workflow reload
in both widget restoration modes, starting from input and nested output images.
The output case edits the second image of a batch and preserves the other image
and the Clipspace selection after saving.
Menu and keyboard/cancel/resize checks use a controlled preparation response;
they do not load SAM. Detection/save cases use real preparation and inference.
Run `python3 -m pytest tests/test_sam_api.py -v` against the current backend
for repeated invalid-path rejection between valid preparation requests. It uses
HTTP without launching Chrome and requires the configured SAM model. Run
`node --experimental-vm-modules --test tests/legacy_sam.test.mjs` for current-image
resizing and missing image metadata with controlled browser objects, including
global and fallback UI exports.
Older frontends without named widget restoration skip the two named detection
cases; their positional save/reload cases still run.
With Playwright and Chrome installed, `python3 -m pytest tests/test_e2e_ui.py`
also checks failure cleanup and JavaScript errors during artifact saving using
intercepted browser requests, without a server.
With a running test server, `IMPACT_E2E_BASE_URL=http://127.0.0.1:18188 python3 -m pytest tests/test_e2e_switches.py`
checks Switch/Combine import, browser reload, routing, and editing through Chrome,
including non-default selection, legacy names, image/mask lists and batches, and
SEGS concatenation. Mask batch checks compare every output pixel with expected
patterns, including resizing, center cropping, batch order, and one-pixel dimensions.
`python3 -m pytest tests/test_e2e_stop_iteration.py` checks in Chrome that
Conditional Stop Iteration ends Run (Instant) and Run (On Change) after the prompt
that reports a true condition and leaves them repeating for a false one, and
that auto queue in another tab keeps running.
`tests/stop_iteration.test.mjs` checks the queue mode and the legacy menu's Auto
Queue state the listener changes.
`tests/receiver_link_id.test.mjs` checks that Image Receiver, Latent Receiver and
Value Receiver go by their own `link_id` without a link and by the node behind the
link with one.
`python3 tests/e2e_conditionings.py` compares conditioning results with core
ComfyUI and checks regional-prompt combination, using the Detailer checkpoint.
`python3 tests/e2e_tutorials.py` imports the original Switch tutorial PNGs,
changes every selection, and compares final output pixels with direct core-node
results. Set `IMPACT_TUTORIALS_DIR` to the tutorial checkout; see the E2E guide
for its input images and OpenPose requirements.
Image checks verify that browser previews contain the current server output,
including rejecting blocked requests and stale pixels served at a new URL.
`python3 tests/e2e_regional.py` checks exact color masks and the localized effect
of all three regional prompts in the restored regional img2img tutorial.
Set `IMPACT_REGIONAL_WORKFLOW` to that PNG or JSON; see the E2E guide for assets
and dependencies. This checks regional processing, not artistic quality.

`tests/test_e2e_widget_catalog.py` loads `workflows/all-impact-nodes.json` in
Chrome and compares each node's live widget names, order, and values with
`workflows/all-impact-nodes.widgets.json`. It checks both positional and named
restoration, including nodes without widgets, aliases, and deprecated nodes.
The catalog is created by UI node search and native Export; see the E2E guide
for recording instructions. It tests loading, not execution of every node.
For each new registered node, first verify the existing trusted catalog, then
extend both fixtures through the recorder and rerun the E2E. Existing snapshot
records must remain unchanged; see [the repository rules](../AGENTS.md).

`node --test tests/lora_wildcard_source.test.mjs` checks dependent dropdown
request ordering, saved selections, query encoding and isolation from existing
nodes, including returning to a category while its older response is pending.
`tests/test_e2e_lora_wildcard_source.py` verifies the same saved-value
contract through Chrome search, editing, native Export and file import in both
restoration modes. Configure its isolated server with
`tests/wildcards/lora_samples`; see the E2E guide.

`python3 tests/e2e_lora_wildcard_inference.py --artifacts /tmp/impact-lora-inference`
checks all four modes and native workflow reload against core LoRA/CLIP/sampler
nodes using real SD1.5 models. Configure the isolated server with
`tests/wildcards/model_samples` and the models listed in the script docstring.
It compares every output pixel, output text, filename, list length and entry order;
browser previews must also match server images. A saved duplicate label must
still select its original row after syntax expansion and native reload in both
restoration modes. Mixed-syntax random/sequential/batch workflows also retain
their original candidates, and leading punctuation is compared with core-node
references. A legacy `pose` category resolves `poses.txt` and survives native
reload even when the alias is absent from current dropdown options. This is
separate from the model-free catalog and delayed-response tests.
Use the deterministic FP32 server options in the E2E guide for pixel equality.
`python3 tests/integration_lora_wildcard_tensors.py --comfy-root /path/to/ComfyUI`
separately compares every conditioning tensor and MODEL/CLIP LoRA patch tensor
and weight with core nodes under ComfyUI's default model-loading settings.
It also checks populated/empty-category punctuation and BREAK conditioning and verifies
that the input models retain no patches. Only unused HTTP route registration
is substituted; model operations are real.

`python3 tests/integration_lora_wildcard_validation.py --comfy-root /path/to/ComfyUI`
uses the real ComfyUI input validator on CPU without loading models, for
Lora Wildcard Source / Modes and Lora Wildcard Selector. Dynamic
category aliases and saved choices remain accepted; invalid literal modes and numbers,
invalid numeric strings and incompatible links are rejected with the expected
input-specific error. Only the MODEL/CLIP input provider and unused HTTP route
registration are substituted. Run separately from the stubbed unit tests.

## Test Suites

### test_encoding.sh (15 tests)
**Purpose**: UTF-8 multi-language encoding validation
**Server**: URL argument; defaults to `http://127.0.0.1:8198`.
Configure an isolated server with `tests/wildcards/samples` before running.
The script never changes configuration or starts/stops server processes.
**Coverage**:
- Korean Hangul characters
- Emoji support
- Chinese characters
- Arabic RTL text
- Mathematical and currency symbols
- Mixed multi-language content
- UTF-8 in dynamic prompts, quantifiers, multi-select

## Quick Start

```bash
# Run against the isolated server described in docs/E2E_TEST_STRATEGY.md
bash test_encoding.sh http://127.0.0.1:18188
```

## Test Infrastructure

- **Encoding suite**: Uses an already-running isolated server; no configuration or process cleanup

## Test Samples

Located in `wildcards/samples/`:
- `아름다운색.txt` - Korean UTF-8 test with 12 symbolic colors
- `test_encoding_*.txt` - UTF-8 encoding test files

## Documentation

- [Wildcard System PRD](../docs/wildcards/WILDCARD_SYSTEM_PRD.md)
- [System Design](../docs/wildcards/WILDCARD_SYSTEM_DESIGN.md)
