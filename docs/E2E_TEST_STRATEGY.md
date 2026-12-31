# E2E Test Strategy

E2E tests use the real ComfyUI frontend in Google Chrome. Execution tests submit
work by clicking **Run**, then verify both backend results and frontend updates.
The supported workflow paths are native JSON/PNG loading and direct UI editing.
API-format import compatibility is outside the scope of these fixes. Some tests
use API-shaped fixtures for setup, then check the native workflow and UI behavior;
that setup does not extend the supported import scope.

## Test coverage

Preview Bridge checks run against an isolated server using the candidate Impact
Pack checkout. Do not replace files in a user's active ComfyUI installation.
With the server ready:

```bash
IMPACT_E2E_BASE_URL=http://127.0.0.1:18172 \
IMPACT_E2E_ARTIFACTS=/tmp/impact-preview-bridge \
IMPACT_E2E_SAM_IMAGE=/path/to/subject.png \
python -m pytest tests/test_e2e_preview_bridge.py tests/test_e2e_legacy_sam.py tests/test_e2e_widget_catalog.py tests/test_sam_api.py -v
```

The Bridge suite creates and wires nodes through Chrome, compares saved and
displayed pixels, and reloads native workflows in both restoration modes. It
checks repeated edits, queued results, registration failure/retry, restored latent
`noise_mask`, and clearing a mask before changing the input. Legacy SAM checks
use real ViT-B detection, repeat temp-file saves for both Bridge types and all
three restoration modes, and compare a second latent Bridge's mask downstream.
These cases require the configured SAM model and the SD1.5 VAE named in
`tests/README.md`; the other Bridge cases need no model weights.
Registration-failure and delayed-result tests control only those boundaries.
SAM responses are captured and forwarded unchanged for pixel comparisons.

Only the legacy SAM cases compute on the GPU. Every other case of the three files
runs on a server started with `--cpu`, so the suite can be split into sessions
that run side by side, one isolated server per session:

```bash
# GPU server: the cases that detect with SAM
IMPACT_E2E_BASE_URL=http://127.0.0.1:18170 \
IMPACT_E2E_ARTIFACTS=/tmp/impact-preview-bridge-sam \
IMPACT_E2E_SAM_IMAGE=/path/to/subject.png \
python -m pytest tests/test_e2e_preview_bridge.py tests/test_e2e_legacy_sam.py -k legacy_sam -v

# --cpu servers, at the same time
IMPACT_E2E_BASE_URL=http://127.0.0.1:18171 \
IMPACT_E2E_ARTIFACTS=/tmp/impact-preview-bridge-cpu \
python -m pytest tests/test_e2e_preview_bridge.py -k "not legacy_sam" -v

IMPACT_E2E_BASE_URL=http://127.0.0.1:18172 \
IMPACT_E2E_ARTIFACTS=/tmp/impact-widget-catalog \
python -m pytest tests/test_e2e_widget_catalog.py -v
```

A session needs a server to itself, with its own port and `--base-directory`:
the cases upload into its input directory, read its history and, in the restart
cases, restart it through that session's `IMPACT_E2E_RESTART_COMMAND`. The
sessions without a model can be split further with `-k`. Together they must
report as many cases as the single command above, with none skipped.

| Script | Setup through the UI | Assertions |
| --- | --- | --- |
| `tests/e2e_wildcards.py` | Create a blank workflow, search for and place ImpactWildcardProcessor and Preview as Text, drag a connection, enter text, select modes, click Run | UTF-8 file expansion, populate/fixed/reproduce behavior, editable/disabled text fields, websocket feedback, preview text |
| `tests/test_e2e_wildcard_cache.py` | Create/link nodes, edit source and seeds, queue, native Export/reload | Seeded selection, static/equal-result cache reuse, changed-result invalidation, linked inputs/subgraphs and saved widget compatibility |
| `tests/test_e2e_wildcard_folder_list.py` | Place ImpactWildcardEncode and ToDetailerPipe, open `Select to add Wildcard` with Nodes 2.0 and on the canvas, enter a folder, go back, pick; click Run with a wildcard that on-demand mode has not loaded; add a node before the server has answered with its list | Folders and entries match the server's wildcard list, `__name__` lands in the text, the hint returns after a pick, the canvas list keeps its names and order, and a node on the screen gets the new number and list after the run and the list after the late answer |
| `tests/test_e2e_wildcard_tutorials.py` | Load hash-pinned tutorial PNGs, Export/reload; run the original LBW graph | Original wildcard widget names/order/values and links in both restoration modes; LBW output pixels match trusted Main |
| `tests/e2e_dd_compat.py` | Load the prepared Detailer graph through the frontend file input, click Run | Successful SEGSDetailer inference with DifferentialDiffusion, output image loaded in the UI, non-degenerate image, changed pixels by mean/std comparison |
| `tests/test_e2e_switches.py` | Create and wire nodes; import prepared graphs and UI-created JSON, reload Chrome, delete connected nodes, reconnect and click Run | Slot identities and typed links, list order, non-default selection and routing, fresh output after reconnecting, output preservation when a Reroute disconnects during loading, the mark on the input a Switch takes and on the output an Inversed Switch sends to, the button in the selection toolbox that selects a node in the switches it is linked to, the range an ImpactInt takes from the switches whose select it is linked to |
| `tests/test_e2e_node_marks.py` | Load a graph whose Pixelwise node warns, with Nodes 2.0 and on the canvas; zoom, pan, drag and collapse the node, click the x, run again, open a subgraph, switch the renderer, undo a change, run a list, load the warned node under another id and a copy of the workflow, put it behind a wildcard node and give that a new seed, put an equal node into the graph, open another tab while the run waits, queue a prompt without a client id, load the page anew while the run waits | The orange frame and the bubble with the warning stand on the node in both renderers and follow it, also after an undo, go with the x and with the next run and come back for a cached node, show only in the graph of the node, a node carries one mark with each different text once, a node that another workflow takes from the cache with the same inputs gets the mark under whatever id and the node with the old id gets none, a node keeps its mark when the server takes it from the cache of a prompt that the pack changed after the page queued it, an equal node that takes the result from the cache in the same prompt is marked too, and a warning or the None of a Switch that arrives while another tab is shown marks the workflow that ran, when its tab is opened again, when it runs from the cache and after the page was loaded anew, and a prompt that no page queued marks nothing and leaves the warning that the page keeps for a cached node |
| `tests/test_e2e_control_bridge.py` | Load two workflows with a Control Bridge inside one and two subgraphs, click Run | The first prompt is interrupted, the page bypasses the node behind the bridge, in the same subgraph and behind the outer subgraph, and the second prompt runs without that node |
| `tests/test_e2e_control_bridge.py` | Add a Control Bridge with Stop between Invert Image Colors and Preview Image, click Run with mode off and with mode on | With mode off the node before the bridge does not run and no picture is shown, with mode on it runs and the picture is shown |
| `tests/test_e2e_image_list_batch.py` | Create image/mask sources and list/batch nodes, Run, native Export/reload, edit the mask; run an empty list alongside an independent output, then connect an image | Displayed pixels/order and native widget compatibility in both restoration modes; empty lists skip the preview without stopping the independent output and recover after connection |
| `tests/test_e2e_assemble_segs_list.py` | Create two images and two SEGS as lists, both Decompose and both Assemble nodes and SEGSPaste, Run, native Export/reload and Run again | After Decompose (SEGS list) and Assemble (SEGS list) every image gets the SEGS of its own place; after Decompose (SEGS) and Assemble (SEGS) every image gets the last one, as before; nodes and links survive both restoration modes |
| `tests/test_e2e_widget_catalog.py` | Load the UI-created catalog and pan to each node at 100% zoom | Every registered node exactly once; live widget names, order, and values match the fixed baseline under positional and named restoration |
| `tests/test_e2e_detailer_hooks.py` | Import seven original hook PNGs, native Export/reload | Hook and consumer widget names/order/typed values and hook wiring survive both restoration modes; unavailable legacy components are not executed |
| `tests/test_e2e_detailer_advanced_options.py` | Run both UI-created advanced-options tutorials, toggle the cycle option, select a cycle, Export/reload and Run | Distinct cycle outputs, unchanged final-only pixels, tiled normal/inpaint conditioning, correct selection, current previews and preserved widgets/wiring |
| `tests/test_e2e_detailer_preview_window.py` | Load a graph with one or two Detailers, press `Impact: Preview in a window` in the selection toolbox, Run, drag the window, native Export/reload, convert the Detailer to a subgraph; then each of the 11 Detailer nodes without the option and with it; with canvas nodes and with Vue nodes | With the option the node shows no preview and keeps its height and its wildcard box while it samples, and the window gets one preview for each step; two Detailers preview in a window each; a window and its node are selected together; the place of the window survives Export/reload; a Detailer in a subgraph previews in its window; every Detailer node previews on the node without the option and in its window with it. Needs `IMPACT_E2E_CHECKPOINT`, and for `FaceDetailer` and `FaceDetailerPipe` the Impact Subpack and `IMPACT_E2E_FACE_DETECTOR` |
| `tests/test_e2e_mask_to_segs.py` | Import a prepared bicubic mask graph, Run, native Export/reload, change the resize widget and Run again | Contour pixels match an explicit clamp reference; saved widget names/order/values survive both restoration modes; changed inputs produce uncached mask outputs |
| `tests/test_e2e_mask_tutorials.py` | Load original tutorial PNG/JSON files, native Export and reload | MaskToSEGS widget names/order/values survive both restoration modes, including the default contour_fill omitted by older four-value workflows |
| `tests/test_e2e_sam_masks.py` | Upload a subject image, import the prepared SAM graph, Run, native Export/import and Run again | Real ViT-B batch count/order/pixels, combined masks and downstream per-SEGS masks match raw SAM predictions for three score regimes; fresh files, browser previews and saved widget mappings survive both restoration modes |
| `tests/test_e2e_sam_tutorials.py` | Load original detector PNG and Mask Pointer JSON; native Export/import in both restoration modes; Run the detector PNG | Original SAM/mask widget names, order and values survive; real BBOX/SAM previews stay identical after reload. Mask Pointer checks loading only, without diffusion execution |
| `tests/test_e2e_lora_wildcard_source.py` | Search for the node, select non-default values, native Export and file import | Delayed creation responses cannot overwrite saved widget names/order/values or category options in either restoration mode |
| `tests/test_e2e_lora_wildcard_selector.py` | Place the node, choose a category and each control of the dropdown, click Run; native Export/reload; refresh the node definitions | The entry on screen is the one submitted and the control moves to the expected entry of the category, also after a refresh; widget names, order and values survive both restoration modes |
| `tests/e2e_lora_wildcard_inference.py` | Import a prepared graph, choose modes, Run, native Export and reload | Real SD1.5 LoRA loading and BREAK conditioning match core-node reference images pixel-for-pixel; four modes preserve output count/order/text and native saved widgets |
| `tests/test_e2e_legacy_sam.py` | Open the legacy SAM dialog from a node and Clipspace, detect twice, save/paste, export and reload | No removed imports, one Clipspace button after reopening/refresh, real detector pixels in saved masks, unchanged RGB, widget names/order/values in both restoration modes |
| `tests/test_sam_api.py` | Upload an image and send preparation requests over HTTP, without launching Chrome | Valid requests succeed before/after repeated invalid type/path rejection; rejected requests are not cached as successful |
| `tests/e2e_tutorials.py` | Import the original Switch tutorial PNGs, change selection widgets, save and reimport JSON | Every selected branch and final output matches direct core-node image results; both selection modes retain the final preview |
| `tests/e2e_regional.py` | Import the regional img2img tutorial and prepared variants, click Run | Exact color masks, output differs from a VAE roundtrip, each regional prompt affects its own region more than distant pixels, browser previews match server images |
| `tests/e2e_conditionings.py` | Import conditioning and regional-prompt graphs, click Run, save and reimport through the file input | Combine/Concat results match core ComfyUI nodes; regional prompts retain both items in order; dynamic slots and links survive loading |

Widget behavior requires direct interaction. Inference tests may load a
prepared workflow because manually assembling that graph is not their subject.
The Detailer graph remains defined in `e2e_dd_compat.py` and is supplied as
a JSON file payload to the frontend file input.

`tests/e2e_ui.py` provides the shared browser interactions. Workflow construction
and editing use the UI; JavaScript reads graph state and locates canvas controls.
Negative tests deliberately inject frontend faults to prove that checks detect
broken behavior. Tests do not call `app.graph.add`, invoke `app.queuePrompt`, or
POST workflows directly. Read-only HTTP requests inspect execution history and
retrieve output images after the UI submits the workflow.
Image assertions also wait for each node's preview to load the current output
filename, then compare its decoded browser pixels with the server image. Reading
those pixels uses a detached canvas without changing the workflow or its UI.

The shell tests using `curl` are API integration tests, not UI E2E tests.
`bash tests/test_encoding.sh http://127.0.0.1:18188` uses the same isolated
server and samples without modifying its configuration or managing processes.

`(cd tests && python -m pytest -c pytest.ini)` includes the isolated loader tests in
`tests/wildcards/test_progressive_loading.py` and `test_lazy_load_verification.py`.
They create temporary TXT/YAML data and check metadata, progressive loading,
YAML preload, cache hits and fresh reloads in both modes.

The API parity diagnostic now uses two already-running isolated servers:

```bash
python tests/wildcards/test_wildcard_final.py --full-url http://127.0.0.1:18188 --on-demand-url http://127.0.0.1:18189
```

Both servers must expose the same `samples/flower`, `samples/jewel` and `colors`
fixtures. The script requires the reported modes to differ as requested, checks
HTTP status and complete expansion, and compares all seven cases. It does not
start servers or edit configuration.


## Prerequisites

Detailer hook CPU regressions use real Impact/ComfyUI code with controlled VAE,
sampling and external noise/Lama backends. Run separately from wildcard stubs:

```bash
IMPACT_COMFY_ROOT=/path/to/ComfyUI \
IMPACT_TUTORIALS_DIR=/path/to/ComfyUI-extension-tutorials \
python -m pytest tests/test_detailer_hooks.py tests/test_detailer_advanced_options.py tests/test_detailer_vae.py -v
IMPACT_TUTORIALS_DIR=/path/to/ComfyUI-extension-tutorials \
IMPACT_E2E_BASE_URL=http://127.0.0.1:18188 \
python -m pytest tests/test_e2e_detailer_hooks.py -v
```

`detailer_hook_cases.py` pins the original PNG hashes at tutorial revision
`ca31a3bae14dbede5366de4904dfedea2697b082`. Saved widget values come from those
PNGs; names/order and defaults for absent historical controls come from the
unchanged catalog records. The CPU suite covers denoise/seed schedules,
noise injection, Unsampler, custom sampler precedence, neutral and nested
composition, CoreML decode callbacks, Preview, Lama skip behavior and retries.
Advanced-option tests additionally check per-cycle pixels and decode counts,
independent samples/masks/batch indices, nested custom sampling policies,
updated crop inputs for overlapping regions, final-image parity, empty/DUMMY
paths, and FaceDetailer image/mask and MaskDetailer batch ordering. VAE tests
verify both inpaint encodes reach the sampler/conditioning with the selected
policy, independent encode/decode modes and safe overlaps.
Cycle-aware post-paste hooks check the current cycle and
final-only state. Default options, including nested combines, preserve
FaceDetailer's existing segmentation-override policy and output pixels.

The separate `workflow/detailer-advanced-options.json` tutorial was created with
Chrome node search, widget editing, port dragging, image upload and native Export.
Its `workflow/detailer-advanced-options.png` reference image embeds that exact
Export. Load the PNG and upload its linked `images/combination-original.png`;
the test does not rebuild it or change the historical PNGs or catalog.
With the example's checkpoint installed and image uploaded, use a `--cache-none`
test server for actual model execution (ten uncached queues across four cases).
Four further cases load the hook/selection detail PNGs in both restoration modes
and check native Export/reload without model execution. All four PNGs must embed
the corresponding committed JSON verbatim:

```bash
IMPACT_TUTORIALS_DIR=/path/to/ComfyUI-extension-tutorials \
IMPACT_E2E_BASE_URL=http://127.0.0.1:18188 \
python -m pytest tests/test_e2e_detailer_advanced_options.py -v
```

The test compares the final cycle byte-for-byte with the option disabled,
checks that the three cycles differ, checks selection of the second image, and
repeats execution after native reload. VAE, sampler and model are not replaced.
Each preview is rendered before comparing browser pixels with server images.
The second native example combines tiled VAE and cycle selection. Its
cases execute normal conditioning with positional restoration and inpaint
conditioning with named restoration, using tile 512 / overlap 256 to exercise
the safe-overlap boundary. Each run and reload is uncached. These SD1.5
executions validate the processing paths, not a model-quality or peak-memory
improvement.

For the Node unit commands below, see the shared
[Node runtime requirement](../tests/README.md#node-unit-tests).

- A working ComfyUI installation with dependencies matching its requirements.
- Impact Pack; also Impact Subpack for the Detailer test.
- Python Playwright and Google Chrome. The scripts default to
  `chromium.launch(channel="chrome")`.
- For Detailer: `SD1.5/realcartoonPixar_v8.safetensors` in checkpoints,
  `bbox/face_yolov8m.pt` in Ultralytics models, and the portrait
  `ComfyUI_00156_.png` in the input directory. Adjust `PROMPT` in the script
  for different local assets.
- Conditioning tests use the same checkpoint and do not require Impact Subpack.

SAM mask tests require an isolated `--cache-none` server with Impact Pack and
Impact Subpack, `sam_vit_b_01ec64.pth` and `bbox/face_yolov8m.pt`. Use the same
SAM weights for the independent predictor and server. No assets are downloaded.

```bash
export IMPACT_E2E_BASE_URL=http://127.0.0.1:18188
export IMPACT_E2E_SAM_IMAGE=/path/to/ComfyUI/input/ComfyUI_00156_.png
export IMPACT_E2E_SAM_MODEL=/path/to/ComfyUI/models/sams/sam_vit_b_01ec64.pth
export IMPACT_TUTORIALS_DIR=/path/to/ComfyUI-extension-tutorials
export IMPACT_E2E_TUTORIAL_IMAGE=/path/to/ComfyUI_temp_xltgv_00001_.png
export IMPACT_E2E_ARTIFACTS=/tmp/impact-sam-e2e
python -m pytest tests/test_e2e_sam_masks.py tests/test_e2e_sam_tutorials.py -v
```

The tiled subject must yield unequal retained counts, including two candidates,
at threshold 0.93; 1.0 exercises fallback and 0.0 retains all three. The suite
rejects inputs that miss these preconditions. It checks both detector outputs,
per-SEGS consumers, preview pixels, uncached execution and both saved widget maps
before/after native reload in positional and named restoration modes.

Original tutorials are `ComfyUI-Impact-Pack/images/detectors-sam.png` and
`ComfyUI-Impact-Pack/workflow/maskpointer.json`. The PNG runs BBOX/SAM with its
original input, using the server-assigned upload name even after a filename
collision. The JSON checks loading and serialization only: its external painted
Clipspace mask is not bundled, so diffusion is not executed. To compare revisions,
compare widget records and decoded-pixel hashes in `results.json`; execution IDs
and output filenames should differ.

Wildcard UI tests require no models. Configure the **test copy** of Impact
Pack to use its tracked samples in `impact-pack.ini`:

```ini
[default]
custom_wildcards = /absolute/path/to/test-copy/tests/wildcards/samples
wildcard_cache_limit_mb = 50
```

Wildcard cache checks use an isolated `--cache-classic` server and an installed
SD1.5 checkpoint. `IMPACT_E2E_CHECKPOINT` overrides the default
`v1-5-pruned-emaonly-fp16.safetensors` for both Chrome and general CPU tensor tests;
`IMPACT_E2E_LORA` overrides `SD1.5/etc/add_detail.safetensors` for the latter.
Use compatible SD1.5 weights and names relative to ComfyUI's model search paths.
Missing models, references or required plugins fail; nothing is downloaded or skipped.

```bash
IMPACT_E2E_BASE_URL=http://127.0.0.1:18188 IMPACT_E2E_ARTIFACTS=/tmp/impact-cache \
  python -m pytest tests/test_e2e_wildcard_cache.py -v
python tests/integration_wildcard_cache.py --comfy-root /path/to/ComfyUI --report /tmp/cache.json
python tests/integration_wildcard_cache_tensors.py --comfy-root /path/to/ComfyUI --report /tmp/tensors.json
```

Run CPU integrations separately from pytest's dependency stubs. The first uses
real hooks/parser/cache keys with HTTP feedback and CLIP substituted; the second
compares real conditioning, MODEL/CLIP patches and BREAK against core nodes.
Chrome checks both restoration modes, reproduce/populate transitions and actual
linked providers, including a text provider inside a subgraph. Promoted-seed
cases put each wildcard node inside a native subgraph and run three fixed queues,
then check manual edits without replacing native projection identity.
Direct-node populate transitions assert actual submitted seeds.
They include nested subgraphs, differing host/interior modes and positional/named restoration.
To repeat warm-cache cases with LRU, start `--cache-lru 10` and run the Chrome
suite with `-k 'fixed_mode_suppresses or populate_reuses or promoted_fixed_seed'`.

Original tutorials are pinned to `ComfyUI-extension-tutorials` revision
`ca31a3bae14dbede5366de4904dfedea2697b082`; `wildcard_tutorial_cases.py` checks PNG
hashes. Native tests preserve widget names/order, typed values and original links
through import/Export/reload. Missing unrelated plugins are tolerated for loading
only; the legacy `sdxl6.png` uppercase `Fixed` mode remains invalid for execution.
Never rewrite the tutorials or trusted catalog to match current runtime output.

```bash
export IMPACT_TUTORIALS_DIR=/path/to/ComfyUI-extension-tutorials
python -m pytest tests/test_e2e_wildcard_tutorials.py -k native -v
python tests/integration_wildcard_tutorial_tensors.py \
  --comfy-root /path/to/ComfyUI --tutorials-root "$IMPACT_TUTORIALS_DIR" \
  --inspire-root /path/to/ComfyUI/custom_nodes/comfyui-inspire-pack \
  --report /tmp/tutorial-tensors.json
```

Tutorial tensors check actual Inspire LBW with an explicit A/B vector, SDXL
LoRA selection, empty-prompt identity and downstream CLIP reuse; SDXLPromptStyler
and BNK are not substituted or executed. Defaults follow these original assets:

| Case | Checkpoint | LoRA(s) |
| --- | --- | --- |
| LBW | `SD1.5/epicrealism_naturalSinRC1VAE.safetensors` | `SD1.5/cloth/2b leotardV2.safetensors` |
| Styler | `SDXL/MOHAWK_v20BackedVAE.safetensors` | `SDXL/person/d.va_xl_v1.safetensors`, `SDXL/person/chun-li_xl_v1.safetensors` |
| Empty prompt | `SDXL/realisticFreedomSFW_alpha.safetensors` | None |

`IMPACT_TUTORIAL_SD15_CHECKPOINT` and `IMPACT_TUTORIAL_SDXL_CHECKPOINT` allow
compatible checkpoint overrides in the tensor script only. Its report records
original/selected names; an override checks node behavior with alternative weights,
not original-model parity. Original PNG inputs, LoRA tags and references stay fixed.

For LBW image parity, capture SaveImage output by running the unchanged original
`wildcard-lbw.png` through Chrome on trusted Main. Restart with the candidate,
same device/version and original checkpoint/LoRA plus Inspire Pack, then run:

```bash
IMPACT_E2E_REFERENCE_IMAGE=/path/to/main-output.png \
  python -m pytest tests/test_e2e_wildcard_tutorials.py -k inference -v
```

This checks browser/server RGB pixels, exact Main parity and the saved seed.

To repeat the wildcard UI test in on-demand mode, set the limit to `0.0001`
and restart the test server. Both modes use the same UI assertions.

For `tests/test_e2e_lora_wildcard_source.py` and `tests/test_e2e_lora_wildcard_selector.py`, instead set `custom_wildcards` to
the test copy's `tests/wildcards/lora_samples` directory and restart. The two
categories have no model dependencies: this suite checks native workflow
restoration without inference. It delays real `/impact/get_items` responses so
the default category arrives after the restored category. Python tests cover
file containment, configured paths, parsing, loading/encoding calls, selection
modes and preservation of existing wildcard results separately.
The same native-loading cases also switch away and return to a category before
its responses arrive. After selecting the second item from the newest response,
an older response for that same category must preserve all saved widget values.

```bash
IMPACT_E2E_BASE_URL=http://127.0.0.1:18188 \
IMPACT_E2E_ARTIFACTS=/tmp/impact-lora-source-e2e \
python -m pytest tests/test_e2e_lora_wildcard_source.py tests/test_e2e_lora_wildcard_selector.py -v
node --test tests/lora_wildcard_source.test.mjs
```

For RGR, run the same tests against the incoming implementation, the fix, and
the incoming implementation again. The final Red must fail on the same
assertions; keep the tests and trusted fixtures unchanged. Restore the fix
before final catalog verification. Catalog recording uses the ordinary Full
Cache setup below, not the LoRA sample directory.

For real LoRA inference, configure `custom_wildcards` as
`tests/wildcards/model_samples` and restart the isolated server. Reuse local
models with `--models-directory`: the script requires
`v1-5-pruned-emaonly-fp16.safetensors` under checkpoints and
`SD1.5/etc/add_detail.safetensors` plus `SD1.5/etc/detailmaker.safetensors` under
loras. It downloads no assets. The reference uses core LoRA loaders, two CLIP
encodings joined by ConditioningConcat, and identical sampler settings. Cases
include a repeated LoRA, signed/scientific weights, literal prompt syntax,
trailing text, an extra LoRA, all four selection modes, and native reload.
Unpatched and distinct-LoRA images must differ so parity cannot pass with
silently ignored patches or duplicated batch entries.
For exact pixel comparisons, start the server with `--deterministic
--force-fp32 --fp32-vae --disable-dynamic-vram --use-pytorch-cross-attention`.
Default FP16/dynamic-VRAM output is not a bitwise pixel oracle for this test.
Reference text enters CLIP through a linked string to avoid the frontend's
dynamic-prompt widget changing literal braces before submission.

```bash
python tests/e2e_lora_wildcard_inference.py --base-url http://127.0.0.1:18188 \
  --artifacts /tmp/impact-lora-inference
```

The separate model integration check compares every conditioning tensor and
all MODEL/CLIP patch tensors and strengths with core nodes, and verifies that
the original inputs remain unpatched. It uses default ComfyUI model settings
and the same local assets, without a running server. Only unused HTTP route
registration is substituted. It performs no sampling or browser actions:

```bash
python tests/integration_lora_wildcard_tensors.py --comfy-root /path/to/ComfyUI
```

Both model checks assert the filename output as well as the selection label;
the Chrome graph connects both string outputs to core PreviewAny nodes. Unit
tests separately cover path separators, reserved filename characters and the
empty-name fallback.

The input-validation integration check runs on CPU and needs ComfyUI but no
model files or running server. It covers Lora Wildcard Source / Modes and Lora
Wildcard Selector. It calls the real core validator with a
substituted MODEL/CLIP input provider and unused route registration. Valid modes,
numeric boundaries, category aliases and saved choices pass; invalid literal
modes, numeric ranges/types and incompatible links fail with the corresponding
input-specific error.

```bash
python tests/integration_lora_wildcard_validation.py --comfy-root /path/to/ComfyUI
```

The model samples also include a negative-weight row before two original rows
with the same LoRA name. The inference suite selects the saved duplicate label,
then exports and reloads it under both widget restoration modes; text, pixels
and widget names/order/values must still identify the original second row.
The same mixed file is executed in random, sequential and batch modes, then
exported and reloaded in both restoration modes. The original seed selections
and batch count must survive. A leading-comma entry checks original punctuation
against core-node image references. The tensor check separately compares both
empty-category and populated-category punctuation/BREAK conditioning.

The Windows path regression uses real `ntpath.commonpath` with simulated link
resolution to another drive. It checks that the excluded file is never read
and that valid categories still work through schema, route and execution; it
is not a Windows filesystem E2E test.

The inference suite also imports a prepared API workflow with legacy category
`pose` while only `poses.txt` exists. It checks the real output, exports through
the native UI, and reloads in both restoration modes with identical widget
names/order/values. This covers a saved alias absent from the current dropdown
options; the catalog fixtures are unchanged.

Nodes rewritten on the V3 schema are compared with what `/object_info` returned
for them as V1 nodes, recorded in `tests/v1_node_info.json`: node ID, input
names, order, types and options, outputs, display name and category. They must
also still answer the V1 call `Node().doit(...)` that other node packs use:

```bash
IMPACT_COMFY_ROOT=/path/to/ComfyUI python -m pytest tests/test_v3_nodes.py tests/test_v3_node_runs.py -v
```

`tests/test_v3_node_runs.py` runs each rewritten node on the inputs of
`tests/v1_node_run_cases.py`, through ComfyUI's executor and by
`Node().doit(...)`, and compares a summary of what it returns with
`tests/v1_node_runs.json`, the summaries of the V1 nodes.

Before rewriting a node, add its record from a server that still runs the V1
node, add its cases to `tests/v1_node_run_cases.py`, and record them on the
checkout that still has the V1 node:

```bash
IMPACT_COMFY_ROOT=/path/to/ComfyUI PYTHONPATH=/path/to/ComfyUI:modules python tests/v1_node_run_cases.py
```

It records the cases that have no record and refuses a node that is rewritten
already. Never regenerate a record from the rewritten node.

## Server setup

Use an isolated checkout/copy and a separate ComfyUI user/output directory.
The scripts create workflows and enqueue jobs; do not point them at a busy
production server. They do not start/stop the server or replace its config.

From the ComfyUI directory containing the test copy:

```bash
python main.py --listen 127.0.0.1 --port 18188 \
  --disable-all-custom-nodes \
  --whitelist-custom-nodes comfyui-impact-pack comfyui-impact-subpack
```

Only Impact Pack is needed for the wildcard and Mask-to-SEGS UI tests. When
testing inside a separate base directory, use ComfyUI's `--base-directory`, `--models-directory`,
and `--input-directory` options to keep test data separate and reuse local models.

## Run

Mask-to-SEGS needs no models. Use a Python environment with the ComfyUI and
Impact Pack dependencies, `tests/requirements.txt`, and Playwright; install Google
Chrome for the browser test. Start the isolated server above with `--cpu` to run
without a GPU, and make sure its Impact Pack checkout is the one under test.
The full widget catalog also needs the Full Cache/sample configuration above.
The standalone CPU command is documented in `tests/README.md`.

Its Chrome test imports a prepared execution graph,
clicks Run, and compares a bicubic mask's output pixels with a core MaskComposite
clamp reference. Native Export and reload preserve non-default widget values,
names, and order under both restoration modes. Browser previews must match the
server images. The fixed node catalog remains unchanged.
After reload, the test changes ImageScaleBy through its widget and checks the
submitted value, cache status of the affected nodes, changed preview filenames,
output dimensions and exact agreement with the reference pixels. Execution
history is saved for both runs so cached replays cannot count as new computation.

```bash
IMPACT_E2E_BASE_URL=http://127.0.0.1:18188 \
IMPACT_E2E_ARTIFACTS=/tmp/impact-mask-to-segs-e2e \
python -m pytest tests/test_e2e_mask_to_segs.py -v
```

For RGR, run the CPU and Chrome mask tests on the original code, the fix, and the
original code again, keeping tests and fixtures unchanged. Both Red runs must
fail on the same behavioral assertions. Restore the fix and rerun the mask tests
and `tests/test_e2e_widget_catalog.py` before preparing the PR.
The CPU boundary and mixed-batch cases must also reject forced float32 conversion
and clamping only the first batch, respectively.
Chrome Red runs stop at the initial pixel mismatch. Native reload and the changed
input run are checked in Green and after restoring the fix.

The tutorial regression suite loads the original `mask_to_segs.png`,
`maskpointer.json` and `segs-manipulation.png` from the extension-tutorials
checkout, then exports and reloads each through the UI. It checks saved widgets,
including the old four-value layout; missing media/model assets do not prevent
this loading check. Original saved values are checked before loading so fixture
updates cannot silently remove the legacy-layout case. Both mask E2E suites
compare JSON values with their types, distinguishing Boolean controls from 0/1.
The tutorial loading test does not execute those workflows. The CPU suite separately
tests the tutorial's holes, nested regions, fill options, expanded crop, drop-size
boundaries, combined regions and mask-list coordinates.

```bash
IMPACT_TUTORIALS_DIR=/path/to/ComfyUI-extension-tutorials \
IMPACT_E2E_BASE_URL=http://127.0.0.1:18188 \
python -m pytest tests/test_e2e_mask_tutorials.py -v
```

Keep the original tutorial files unchanged when comparing the base and fix. The
reviewed examples are from tutorial commit `ca31a3bae14dbede5366de4904dfedea2697b082`.

From the Impact Pack root:

```bash
python tests/e2e_wildcards.py --base-url http://127.0.0.1:18188
python tests/e2e_dd_compat.py --base-url http://127.0.0.1:18188
python tests/e2e_conditionings.py --base-url http://127.0.0.1:18188
```

Switch regression tests use pytest and need no models:

```bash
IMPACT_E2E_BASE_URL=http://127.0.0.1:18188 \
IMPACT_E2E_ARTIFACTS=/tmp/impact-switch-e2e \
python -m pytest tests/test_e2e_switches.py -v
```

Each case receives a fresh Chrome context and saves its own screenshot and
trace. `-k workflow_import` selects loading/reloading; `-k disconnect` selects
disconnect-related cases. Node creation, link dragging, file input, browser reload,
Delete, and Run use browser actions. JavaScript only reads graph state.
The frontend may restore wildcard slots to their declared `*` type on load;
the tests preserve link types and verify execution rather than transient labels.

The Switch cases use a blank workflow before importing, and the loader
waits for replacement nodes after configuration. Prepared workflows have three
distinct inputs or outputs and `select=2`; assertions compare against the file,
not just the graph observed before loading. Deleting an unselected connection
must preserve selection and output. The Reroute case verifies that rejecting an
old Reroute connection during loading does not shift the remaining output slots.
Interactive reconnect cases change the source text to detect stale results.
Wildcard-output cases create ValueReceiver and Switch/List nodes through the UI,
connect them in both orders, run, and save/reload a native JSON workflow. They
check the widget names and order plus positional `widgets_values`, following
the repository's workflow compatibility rule in `AGENTS.md`.

Switch loading regressions have a focused suite:

```bash
node --experimental-vm-modules --test tests/switch_load_shape.test.mjs
IMPACT_E2E_BASE_URL=http://127.0.0.1:18188 \
IMPACT_E2E_ARTIFACTS=/tmp/impact-switch-loading-e2e \
python -m pytest tests/test_e2e_switch_loading.py -v
```

It checks the three unconnected Switch aliases against the unchanged catalog
snapshot before and after native Export/reload. Separate legacy-workflow fixtures
contain 16 dynamic inputs. They were prepared from `switch-inputs.json` to simulate
saved unused slots, then loaded, executed, and exported through Chrome on the
trusted Main revision `f5d6d43`. The cases derive from them switches saved with
4 inputs, an empty input before a linked one, a select past the links (4, 5 and 99),
the `LatentSwitch` and `SEGSSwitch` aliases, and no link at all. A loaded switch
has the shape the editor keeps: its linked inputs in their saved order, numbered
without gaps, then one empty input, and a select limit equal to the number of
linked inputs. A select that named a linked input names it under its new number;
one that named an empty input or none takes the last linked input before it, or
`input1`. A switch without links keeps its select. Each case checks select, its
limit, the inputs with their links and the text of the Run, in both restoration
modes and again after native Export/reload. The same rule holds for the outputs
of `ImpactInversedSwitch`: cases derived from `inversed-switch-outputs.json` save
up to 16 outputs, each linked one to its own Preview as Text, and check select,
its limit, the outputs with the nodes linked to them and which Preview the Run
sends the input to.

Connection-type restoration and execution checks need no models. Start the
isolated server with `--cache-none` so the execution cases cannot reuse results:

```bash
node --experimental-vm-modules --test tests/connection_types.test.mjs
IMPACT_E2E_BASE_URL=http://127.0.0.1:18188 \
IMPACT_E2E_ARTIFACTS=/tmp/impact-connection-types-e2e \
python -m pytest tests/test_e2e_connection_types.py -v
```

Chrome creates Control Bridge, both conditional branches, Compare, and Nth Item
before or after an upstream Inversed Switch, connects its dynamic second output,
then uses native Export/load/re-export/load. Both widget restoration modes must
preserve explicit non-default widget values and their names/order, both saved
value representations, and links while restoring every data input/output type.
The checks use the shared browser fixture and existing native export/widget
helpers. The unit checks cover unavailable source nodes and
slots, saved link types, and resolving an unknown type on a later connection.

Ten additional consumer-first cases execute each restored node after both
native loads, in both restoration modes. Queue history and browser text must
show both branch selections (42/7), true/false comparisons, and last/first
selection from the two-item list [42, 7]. Control Bridge must pass, block and
resume its value in Stop mode. Mute/Bypass checks observe real browser
continuation requests, downstream node modes and resumed outputs; they do not
mock websocket events or accept arbitrary execution errors. The native exports
also retain widget arrays, named values and links. Use `-k consumer_executes`
to run these execution cases alone.

Legacy SAM compatibility tests use the separate **Open in SAM Detector** dialog
and the **Impact SAM Detector** button inside **Menu → Edit → Clipspace**:

```bash
IMPACT_E2E_BASE_URL=http://127.0.0.1:18188 \
IMPACT_E2E_SAM_IMAGE=/path/to/subject.png \
IMPACT_E2E_ARTIFACTS=/tmp/impact-legacy-sam-e2e \
python -m pytest tests/test_e2e_legacy_sam.py -v
```

Install the model configured by `sam_editor_model` on the isolated server.
Detection tests skip when `IMPACT_E2E_SAM_IMAGE` is unset; named-restoration
cases also skip on older frontends without that setting. Positional save/reload
cases still run on those frontends. The tests forward
the real detector response without substituting a mask, compare saved outputs
and browser previews, and reload native exports in positional and named modes.
The second edit starts from the first saved temporary image and checks that two
clicks produce exactly one positive and one negative point. The separate menu
test checks repeated opening without running detection.
Menu and keyboard/cancel/resize tests fulfill `/sam/prepare` with 200 to avoid
loading a model they do not inspect. Detection/save tests use real preparation
and inference; their detector response is captured and forwarded unchanged
because `Response.body()` returned an empty PNG POST body in the tested Chrome.
Detection starts from both an uploaded input and a SaveImage output in a nested
subfolder, with both native restoration modes. The output scenario creates a
two-image batch through the UI and edits the second image. Saving must preserve
the first image's URL and metadata, the selected index and its dropdown display.
Native export/import checks are concentrated in these save scenarios.
Event checks cover keyboard
shortcuts, cancellation without changing the image widget, resizing and opening
a different image. No Vue MaskEditor extension API is required.

Run `python -m pytest tests/test_sam_api.py -v` against the current backend for
the three HTTP checks. These share one uploaded image and require the configured
SAM model, but do not launch a browser. Invalid type/path requests are rejected
twice between valid preparation requests, so rejection cannot be cached as
success. The frontend 1.42.15 / backend 0.19.3 comparison runs only
`tests/test_e2e_legacy_sam.py`; its older path resolver is outside these API checks.

`node --experimental-vm-modules --test tests/legacy_sam.test.mjs` checks that
resizing redraws only the current image after reopening and that mask upload
creates missing image metadata for core preview refresh. It loads the shipped
SAM module with controlled UI exports and canvas/event objects, exercising both
global UI exports and the dynamic UI-module fallback. This checks those import
contracts; it does not substitute for browser testing an older frontend release.

The all-node catalog requires **Full Cache mode** because the trusted snapshot
includes wildcard picker values displaying `Select Wildcard 🟢 Full Cache`.
In the test copy's `impact-pack.ini`, set `wildcard_cache_limit_mb` above the
total size of bundled and custom wildcard files, then restart the server.
The example value of `50` is sufficient only when that total is below 50 MB.
Both pytest and the recorder check `/impact/wildcards/list/loaded` before loading
the catalog and fail with setup instructions if `on_demand_mode` is true.
Keep the trusted fixtures unchanged; the separate wildcard UI suite covers
On-Demand behavior.

The all-node catalog is a native workflow exported by ComfyUI, not a graph
assembled in Python or JavaScript. Before starting a node addition, run the
catalog pytest command below against the trusted fixtures and require a pass.
Keep those fixtures unchanged while implementing the new node. Then extend the
catalog on a test server:

```bash
python tests/test_e2e_widget_catalog.py --base-url http://127.0.0.1:18188 \
  --artifacts /tmp/impact-catalog-recording
```

The recorder first loads the existing workflow and compares it with the fixed
snapshot in both restoration modes. It then searches for and places only the
new registered node types through Chrome, including aliases and deprecated
nodes, and clicks native **Export** into the artifact directory. Existing nodes
and their expected records are preserved. It reloads this candidate in both
modes, then completes browser error checks and artifact saving before replacing
either fixture. Failure during these steps leaves both original files unchanged;
when no nodes are new, the recorder only verifies them.
The baseline records frontend widget name/value pairs in their original order,
including frontend-added controls and empty lists for nodes without widgets.
Text widgets are also checked against their DOM input values. No image matching
or backend input schema is used as the widget oracle.

Run the regression test separately:

```bash
IMPACT_E2E_BASE_URL=http://127.0.0.1:18188 \
IMPACT_E2E_ARTIFACTS=/tmp/impact-catalog-e2e \
python -m pytest tests/test_e2e_widget_catalog.py -v
```

Pytest never regenerates the baseline. Review fixture changes against the widget
compatibility rule instead of accepting new names or order by rerecording them.
Loading a workflow through broken code must never redefine its expected state.
Fix existing failures before extending the catalog, and restore missing fixtures
from a trusted revision. Include the new node, workflow addition, and its widget
record in the same change, then rerun the full catalog E2E.
Recorder regression cases deliberately corrupt widget names, order, values, and
value types. Separate cases inject an asynchronous browser error or a trace-saving
failure after exporting a candidate. Each checks that failure leaves both trusted
fixture files byte-for-byte unchanged.
The catalog suite includes a static fixture-coverage check, ordinary Chrome UI
checks, and recorder-protection tests with injected faults. The three recorder
publication cases use two real node types and a scoped registration list to test
successful saving and session failures; they do not establish full catalog coverage.
The source registration list detects missing or newly added nodes. This catalog
tests native workflow loading and rendering; its unconnected nodes are not an
inference workflow. Runtime behavior remains covered by the other E2E suites.
Model and input filenames are compared as saved widget values. Their files are
not required for this loading test; ComfyUI may report missing-model setup
warnings. Node registration and widget comparisons are still required.
Two direct-creation cases also check that label-filter presets start at `all`,
append a selected label to the text field, and retain both values after export
and reload.

The label-filter hook execution cases connect the hook to Preview as Text and
click Run before and after native export/reload, in both widget restoration
modes. They cover freshly created nodes without a `segs` input. The selected
preset, label text, widget order, and positional saved values must survive loading
while hook creation succeeds.
The all-node catalog records the node recreated through Chrome deletion, node
search, and native Export; its widget snapshot changes only the replacement
node's ID and record position, preserving every expected widget name and value.

Branching tests connect Inversed Switch through three distinct image operations
back into Switch, including both legacy names. Selection changes through the UI
must produce the expected pixels and final output, including after reimport.
Their contract follows the tutorial's `switch.md`: prompt mode disconnects links
before execution and uses ImpactInt/Primitive selectors; execution mode accepts
computed integer outputs and requests only the selected input. The execution-mode
cases derive selection from a core GetImageSize node's batch-count output.
An input that raises on execution must be harmless while unselected, must raise
when selected, and must become harmless again after switching back.
The prompt-selection cases also check multiple consumers per output and removal
of every unselected link. Chained switches with an unconnected selected output
must disable that branch and recover when the selection becomes valid again.
Extra PreviewImage outputs on intermediate branches are limited to prompt mode.
The tutorial warns that output nodes (including PreviewBridge) inside execution-mode
branches can force evaluation and propagate ExecutionBlocker to the rejoining Switch;
its supported example removes or mutes those endpoints.

The suite also covers both selection modes, the legacy Switch names, SEGS
concatenation, and image/mask list and batch nodes. Image checks compare count,
order, dimensions, and pixel values before and after importing the saved graph.
Mask batch cases use asymmetric grayscale patterns and their inverses, assembled
into batches by core ComfyUI nodes. Every output pixel is compared with a PIL
reference using explicit crop boxes and Lanczos resizing. Cases cover a single
input, equal sizes, enlargement, reduction, center cropping on both axes, three
inputs, multiple masks per input, and one-pixel width or height. Disabling center
cropping, reversing output order, or dropping batch items must fail these checks
even when workflow execution succeeds.

Regression checks must fail when file importing is bypassed, selection is
unconditionally reset to 1, or the Inversed Switch configuration guard is
removed. Also check the original loading failure, obsolete self-connection,
and missing `select=0` recovery against their corresponding cases.
Replacing dynamic lazy inputs with a plain dictionary or discarding an Inversed
Switch's routing information after its first consumer must fail the branching tests.
Preview checks include a red-to-blue output update, blocked image requests, and
serving the previous red image at the new output URL. Both broken display cases
must be rejected even though backend execution succeeds.

To test the original PNG examples, clone `ComfyUI-extension-tutorials` next to
ComfyUI or set its location explicitly:

```bash
IMPACT_TUTORIALS_DIR=/path/to/ComfyUI-extension-tutorials \
python tests/e2e_tutorials.py --base-url http://127.0.0.1:18188 \
  --artifacts /tmp/impact-tutorial-e2e
```

This checks `switch-simple.png`, `inversed-switch-simple.png`,
`select_on_execution.png`, and `select_on_prompt.png`. It requires ControlNet
Auxiliary's OpenPose node and its models, plus the samples' input images:
`ComfyUI_00289_.png`, `ComfyUI_temp_fyzuo_00038_.png`, `example.png`, and `chunli.png`.
Inputs and models are not downloaded or replaced by the test.

For `regional-sampler-img2img.png`, restore the original embedded source image
and color map first: the published example contains `[IMAGE DATA]` placeholders.
The same assets are embedded in Inspire Pack's `regional-conditioning-img2img.png`.
This creates a separate JSON and checks that both nodes refer to the same files:

```bash
python - /path/to/ComfyUI-extension-tutorials /tmp/regional-sampler-img2img.json <<'PY'
import json
import sys
from pathlib import Path
from PIL import Image

root = Path(sys.argv[1])
with Image.open(root / "ComfyUI-Impact-Pack/workflow/regional-sampler-img2img.png") as image:
    workflow = json.loads(image.info["workflow"])
with Image.open(root / "ComfyUI-Inspire-Pack/workflow/regional-conditioning-img2img.png") as image:
    source = {node["id"]: node for node in json.loads(image.info["workflow"])["nodes"]}
nodes = {node["id"]: node for node in workflow["nodes"]}
for node, slot in ((35, 3), (49, 1)):
    assert nodes[node]["type"] == source[node]["type"]
    assert nodes[node]["widgets_values"][0] == source[node]["widgets_values"][0]
    data = source[node]["widgets_values"][slot]
    assert data.startswith("data:image/")
    nodes[node]["widgets_values"][slot] = data
Path(sys.argv[2]).write_text(json.dumps(workflow))
PY
```

The test accepts a restored PNG or JSON and normalizes the obsolete image
filenames to `#DATA`, keeping the embedded pixels. It requires Inspire Pack,
Essentials, and the checkpoint named in the sample:

```bash
IMPACT_REGIONAL_WORKFLOW=/path/to/restored/regional-sampler-img2img.json \
python tests/e2e_regional.py --base-url http://127.0.0.1:18188 \
  --artifacts /tmp/impact-regional-e2e
```

Mask expectations come directly from RGB equality on the original color map,
independently of the mask nodes. With the original seed and sampling settings,
the test changes one regional prompt at a time. The average pixel change inside
that region must exceed one 8-bit level and twice the change far outside it.
Boundary margins exclude mask overlap and VAE decoding effects. This detects
ignored or misplaced regions; it does not judge the artistic quality or exact
semantic content of a generated image. A plain VAE roundtrip must also differ
from the sampled output. The test records the measured regional differences.

Headless Chrome is the default and still receives real mouse, keyboard, and
file-input events. To watch the same interactions in a visible Chrome window,
use `--headed` on a machine with a display:

```bash
python tests/e2e_wildcards.py --headed --artifacts /tmp/impact-wildcard-ui
```

Common options:

- `--base-url`: test server URL (default `http://127.0.0.1:18188`).
- `--browser-channel`: Playwright browser channel (default `chrome`).
- `--headed`: show the browser window.
- `--timeout`: execution timeout in seconds (default `600`).
- `--artifacts`: directory for the final screenshot and Playwright trace.
  Defaults to a new temporary directory printed at startup.

Any failed assertion, workflow failure, timeout, or uncaught browser JavaScript
error makes the script exit nonzero. On completion or failure, inspect
`final.png` and `trace.zip` in the artifact directory:

```bash
playwright show-trace /tmp/impact-wildcard-ui/trace.zip
```

Screenshot, trace, and browser cleanup are attempted independently. If the
page has closed, the original test error is preserved and trace saving is
still attempted. Cleanup failures are logged and fail an otherwise successful run.
Browser JavaScript errors are checked after cleanup, including errors raised while
the final screenshot or trace is being saved. An earlier test failure is preserved.

The trace records UI actions and DOM snapshots, so it is possible to distinguish
frontend interaction failures from server or model failures. These scripts are
run separately from the standalone unit tests in `tests/pytest.ini`.
