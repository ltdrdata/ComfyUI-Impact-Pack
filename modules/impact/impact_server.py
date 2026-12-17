import io
import logging
import os
import random
import threading
import traceback
from io import BytesIO

import comfy
import comfy.model_base
import comfy.sd
import folder_paths
import impact
import impact.bridge_nodes as bridge_nodes
import impact.core as core
import impact.impact_pack as impact_pack
import impact.impact_sampling as impact_sampling
import impact.utils as utils
import nodes
import numpy as np
import torchvision
from aiohttp import web
from comfy_execution.graph_utils import is_link
from impact.utils import to_tensor
from PIL import Image
from segment_anything import SamPredictor
from server import PromptServer

# the masks of the prompt points on the image of the last /sam/prepare.
# The editor places its models itself and never goes through ComfyUI's model management: it runs beside a workflow,
# whose models it must not load, unload or move.
predict_masks = None

sam_lock = threading.Condition()

last_prepare_data = None

# from the answer of /sam/prepare until its thread has loaded the model or failed: /sam/detect waits for it
sam_loading = False

sam_kinds = ('sam', 'sam2', 'sam3')

# where the README tells to download the models of each kind
sam_model_sources = {
    'sam': {"links": [["sam_vit_b_01ec64.pth", "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"],
                      ["The SAM models converted to .safetensors (kornia/sam)", "https://huggingface.co/kornia/sam"],
                      ["MobileSAM (mobile_sam.pt)", "https://github.com/ChaoningZhang/MobileSAM"]]},
    'sam2': {"links": [["The SAM2 models (facebookresearch/sam2)", "https://github.com/facebookresearch/sam2"]],
             "names": list(impact_pack.sam2_config_table)},
    'sam3': {"links": [["sam3.1_multiplex_fp16.safetensors (1.75 GB)", "https://huggingface.co/Comfy-Org/sam3.1/resolve/main/checkpoints/sam3.1_multiplex_fp16.safetensors"],
                       ["SAM License", "https://huggingface.co/Comfy-Org/sam3.1/blob/main/LICENSE"]],
             "command": "hf download Comfy-Org/sam3.1 checkpoints/sam3.1_multiplex_fp16.safetensors --local-dir models"},
}


def sam_kind_of(model_name):
    if impact_pack.is_sam3(model_name):
        return 'sam3'
    if model_name in impact_pack.sam2_config_table:
        return 'sam2'
    return 'sam'


def sam_editor_models():
    """The only models that the SAM editor loads, as {kind: {name: path}}: the files that SAMLoader lists, of a kind that the pack can build."""
    models = {kind: {} for kind in sam_kinds}
    for name in impact_pack.sam_model_files():
        kind = sam_kind_of(name)
        # a SAM2 file that sam2_config_table does not name has no config to build it with
        if kind == 'sam' and os.path.basename(name).lower().startswith('sam2'):
            continue
        path = folder_paths.get_full_path("sams", name)
        if path is None and kind == 'sam3':
            path = folder_paths.get_full_path("checkpoints", name)
        if path is not None:
            models[kind][name] = path
    return models


def sam_editor_model(kind, model_name):
    """The path of the model to load and what keeps the editor from loading it.
    The name is only looked up in sam_editor_models(), never made into a path, so no other file is loaded."""
    models = sam_editor_models()[kind]
    path = models.get(model_name)
    missing = []
    if path is None:
        missing.append('model_not_found' if models else 'no_model_of_kind')
    if kind == 'sam2' and not core.is_sam2_available:
        missing.append('sam2_package_missing')
    if kind == 'sam3' and not hasattr(comfy.model_base, 'SAM3'):
        missing.append('sam3_unsupported')
    return path, missing


def async_prepare_sam(*args):
    global sam_loading
    with sam_lock:
        try:
            prepare_sam(*args)
        finally:
            sam_loading = False
            sam_lock.notify_all()


def prepare_sam(kind, model_name, model_path, cpu, filename):
    with sam_lock:
        global predict_masks
        predict_masks = None

        image = nodes.LoadImage().load_image(filename)[0]
        image = np.clip(255. * image.cpu().numpy().squeeze(), 0, 255).astype(np.uint8)

        if kind == 'sam3':
            # SAMLoader's checkpoint loader may hand the model to the model management at once; this loader never does
            sam = core.SAM3Wrapper(comfy.sd.load_diffusion_model(model_path))
            # SAM3 takes its input on ComfyUI's device and encodes the image with every prompt
            model = sam.model.model
            device = comfy.model_management.get_torch_device()

            def predict(points, plabs, threshold):
                return sam.predict(image, points, plabs, None, threshold)
        else:
            if kind == 'sam2':
                predictor = core.SAM2ImagePredictor(core.build_sam2(impact_pack.sam2_config_table[model_name], model_path, device="cpu"))
            else:
                predictor = SamPredictor(core.load_sam(impact_pack.sam_vit_kind(model_name), model_path))

            model = predictor.model
            device = 'cpu' if cpu else comfy.model_management.get_torch_device()

            model.to(device=device)
            predictor.set_image(image)
            model.cpu()

            def predict(points, plabs, threshold):
                return core.sam_predict(predictor, points, plabs, None, threshold)

        def predict_on_device(points, plabs, threshold):
            model.to(device=device)
            try:
                return predict(points, plabs, threshold)
            finally:
                model.cpu()

        predict_masks = predict_on_device


@PromptServer.instance.routes.get("/impact/sam/models")
async def sam_models(request):
    config = impact.config.get_config()
    return web.json_response({"models": {kind: list(models) for kind, models in sam_editor_models().items()},
                              "ini": {"model": config['sam_editor_model'], "cpu": config['sam_editor_cpu']}})


@PromptServer.instance.routes.post("/sam/prepare")
async def sam_prepare(request):
    global last_prepare_data, sam_loading
    data = await request.json()
    accepted = data.pop('accept_running_workflow', False) is True

    with sam_lock:
        if predict_masks is not None and last_prepare_data == data:
            return web.Response(status=200)

        config = impact.config.get_config()
        if data['sam_model_name'] == 'auto':
            model_name = config['sam_editor_model']
            kind = sam_kind_of(model_name)
        else:
            model_name, kind = data['sam_model_name'], data.get('sam_kind')
            if kind not in sam_kinds or not isinstance(model_name, str):
                return web.Response(status=400, text="Unknown SAM kind or model")

        model_path, missing = sam_editor_model(kind, model_name)
        if missing:
            logging.error(f"[Impact Pack] The SAM editor cannot use the selected {kind} model: {', '.join(missing)}")
            guide = {"kind": kind, "missing": missing}
            if model_path is None:
                guide.update(sam_model_sources[kind], folders=folder_paths.get_folder_paths("sams") + (folder_paths.get_folder_paths("checkpoints") if kind == 'sam3' else []))
            if 'sam2_package_missing' in missing:
                guide["install"] = core.sam2_install_command
            if 'sam3_unsupported' in missing:
                guide["message"] = core.sam3_unavailable_message
            return web.json_response(guide, status=400)

        filename = data["filename"]
        _, image_dir = folder_paths.annotated_filepath(filename)

        if image_dir is None:
            typ = data['type'] if data['type'] != '' else 'output'
            if folder_paths.get_directory_by_type(typ) is None:
                return web.Response(status=400)
            filename = f"{os.path.join(data['subfolder'] or '', filename)} [{typ}]"

        try:
            folder_paths.get_annotated_filepath(filename)
        except ValueError:
            return web.Response(status=400)

        # a running workflow needs its memory: the editor loads beside it only when the user accepts that
        running, _ = PromptServer.instance.prompt_queue.get_current_queue_volatile()
        if running and not accepted:
            return web.json_response({"reason": "workflow_running"}, status=409)

        logging.info(f"[Impact Pack] Loading SAM model '{model_path}'")
        cpu = data.get('sam_editor_cpu', config['sam_editor_cpu']) is True

        last_prepare_data = data
        sam_loading = True
        thread = threading.Thread(target=async_prepare_sam, args=(kind, model_name, model_path, cpu, filename,))
        thread.start()

        logging.info("[Impact Pack] SAM model loaded. ")
    return web.Response(status=200)


@PromptServer.instance.routes.post("/sam/release")
async def release_sam(request):
    global predict_masks

    with sam_lock:
        predict_masks = None

    logging.info("[Impact Pack]: unloading SAM model")
    return web.Response(status=200)


@PromptServer.instance.routes.post("/sam/detect")
async def sam_detect(request):
    data = await request.json()

    points = []
    plabs = []

    for p in data['positive_points']:
        points.append(p)
        plabs.append(1)

    for p in data['negative_points']:
        points.append(p)
        plabs.append(0)

    with sam_lock:
        sam_lock.wait_for(lambda: not sam_loading)
        if predict_masks is None:
            return web.Response(status=400)

        mask = utils.combine_masks2(predict_masks(points, plabs, data['threshold']))

    if mask is None:
        return web.Response(status=400)

    image = mask.reshape((-1, 1, mask.shape[-2], mask.shape[-1])).movedim(1, -1).expand(-1, -1, -1, 3)
    i = 255. * image.cpu().numpy()

    img = Image.fromarray(np.clip(i[0], 0, 255).astype(np.uint8))

    img_buffer = io.BytesIO()
    img.save(img_buffer, format='png')

    return web.Response(body=img_buffer.getvalue(), headers={'Content-Type': 'image/png'})


@PromptServer.instance.routes.get("/impact/wildcards/refresh")
async def wildcards_refresh(request):
    impact.wildcards.wildcard_load()
    return web.Response(status=200)


@PromptServer.instance.routes.get("/impact/wildcards/list")
async def wildcards_list(request):
    data = {'data': impact.wildcards.get_wildcard_list()}
    return web.json_response(data)


@PromptServer.instance.routes.get("/impact/wildcards/list/loaded")
async def wildcards_list_loaded(request):
    """
    Get list of actually loaded wildcards (progressive loading in on-demand mode).

    Returns:
        - In on-demand mode: only wildcards that have been loaded into memory
        - In full cache mode: same as /wildcards/list (all wildcards)
    """
    data = {
        'data': impact.wildcards.get_loaded_wildcard_list(),
        'on_demand_mode': impact.wildcards.is_on_demand_mode(),
        'total_available': len(impact.wildcards.available_wildcards) if impact.wildcards.is_on_demand_mode() else len(impact.wildcards.wildcard_dict)
    }
    return web.json_response(data)


@PromptServer.instance.routes.post("/impact/wildcards")
async def populate_wildcards(request):
    data = await request.json()
    populated = impact.wildcards.process(data['text'], data.get('seed', None))
    return web.json_response({"text": populated})


segs_picker_map = {}

@PromptServer.instance.routes.get("/impact/segs/picker/count")
async def segs_picker_count(request):
    node_id = request.rel_url.query.get('id', '')

    if node_id in segs_picker_map:
        res = len(segs_picker_map[node_id])
        return web.Response(status=200, text=str(res))

    return web.Response(status=400)


@PromptServer.instance.routes.get("/impact/segs/picker/view")
async def segs_picker(request):
    node_id = request.rel_url.query.get('id', '')
    idx = int(request.rel_url.query.get('idx', ''))

    if node_id in segs_picker_map and idx < len(segs_picker_map[node_id]):
        img = to_tensor(segs_picker_map[node_id][idx]).permute(0, 3, 1, 2).squeeze(0)
        pil = torchvision.transforms.ToPILImage('RGB')(img)

        image_bytes = BytesIO()
        pil.save(image_bytes, format="PNG")
        image_bytes.seek(0)
        return web.Response(status=200, body=image_bytes, content_type='image/png', headers={"Content-Disposition": f"filename={node_id}{idx}.png"})

    return web.Response(status=400)


@PromptServer.instance.routes.get("/view/validate")
async def view_validate(request):
    if "filename" in request.rel_url.query:
        filename = request.rel_url.query["filename"]
        subfolder = request.rel_url.query["subfolder"]
        filename, base_dir = folder_paths.annotated_filepath(filename)

        if filename == '' or filename[0] == '/' or '..' in filename:
            return web.Response(status=400)

        if base_dir is None:
            base_dir = folder_paths.get_input_directory()

        file = os.path.join(base_dir, subfolder, filename)

        if os.path.isfile(file):
            return web.Response(status=200)

    return web.Response(status=400)


@PromptServer.instance.routes.get("/impact/validate/pb_id_image")
async def view_pb_id_image(request):
    if "id" in request.rel_url.query:
        pb_id = request.rel_url.query["id"]

        if pb_id not in core.preview_bridge_image_id_map:
            return web.Response(status=400)

        file, _ = core.preview_bridge_image_id_map[pb_id]
        if os.path.isfile(file):
            return web.Response(status=200)

    return web.Response(status=400)


@PromptServer.instance.routes.get("/impact/set/pb_id_image")
async def set_previewbridge_image(request):
    try:
        if "filename" in request.rel_url.query:
            node_id = request.rel_url.query["node_id"]
            filename = request.rel_url.query["filename"]
            path_type = request.rel_url.query["type"]
            subfolder = request.rel_url.query["subfolder"]
            filename, output_dir = folder_paths.annotated_filepath(filename)

            if filename == '' or filename[0] == '/' or '..' in filename:
                return web.Response(status=400)

            if output_dir is None:
                if path_type == 'input':
                    output_dir = folder_paths.get_input_directory()
                elif path_type == 'output':
                    output_dir = folder_paths.get_output_directory()
                else:
                    output_dir = folder_paths.get_temp_directory()

            output_dir = os.path.abspath(output_dir)
            file = os.path.abspath(os.path.join(output_dir, subfolder, filename))
            if os.path.commonpath((output_dir, file)) != output_dir:
                return web.Response(status=400)

            item = {
                'filename': filename,
                'type': path_type,
                'subfolder': subfolder,
            }
            pb_id = core.set_previewbridge_image(node_id, file, item)

            return web.Response(status=200, text=pb_id)
    except Exception:
        traceback.print_exc()

    return web.Response(status=400)


@PromptServer.instance.routes.get("/impact/get/pb_id_image")
async def get_previewbridge_image(request):
    if "id" in request.rel_url.query:
        pb_id = request.rel_url.query["id"]

        if pb_id in core.preview_bridge_image_id_map:
            _, path_item = core.preview_bridge_image_id_map[pb_id]
            return web.json_response(path_item)

    return web.Response(status=400)


@PromptServer.instance.routes.get("/impact/view/pb_alpha_preview")
async def view_previewbridge_alpha_preview(request):
    query = request.rel_url.query
    try:
        picture = bridge_nodes.PreviewBridge.alpha_preview(query["node_id"], query["alpha_as_mask"] == "true", int(query.get("index", 0)))
    except (KeyError, ValueError):
        return web.Response(status=400)
    if picture is None:
        return web.Response(status=404)
    data = BytesIO()
    Image.fromarray(np.clip(255. * picture[0].cpu().numpy(), 0, 255).astype(np.uint8)).save(data, "PNG", compress_level=1)
    return web.Response(body=data.getvalue(), content_type="image/png", headers={"Cache-Control": "no-store"})


@PromptServer.instance.routes.get("/impact/view/pb_id_image")
async def view_previewbridge_image(request):
    if "id" in request.rel_url.query:
        pb_id = request.rel_url.query["id"]

        if pb_id in core.preview_bridge_image_id_map:
            file, _ = core.preview_bridge_image_id_map[pb_id]

            with Image.open(file):
                filename = os.path.basename(file)
                return web.FileResponse(file, headers={"Content-Disposition": f"filename=\"{filename}\""})

    return web.Response(status=400)


def onprompt_for_switch(json_data):
    inversed_switch_info = {}
    onprompt_switch_info = {}
    onprompt_cond_branch_info = {}
    disabled_switch = set()


    for k, v in json_data['prompt'].items():
        if 'class_type' not in v:
            continue

        cls = v['class_type']
        if cls == 'ImpactInversedSwitch':
            if 'sel_mode' in v['inputs'] and v['inputs']['sel_mode'] and 'select' in v['inputs']:
                select_input = v['inputs']['select']
                if isinstance(select_input, list) and len(select_input) == 2:
                    input_node = json_data['prompt'][select_input[0]]
                    if input_node['class_type'] == 'ImpactInt' and 'inputs' in input_node and 'value' in input_node['inputs']:
                        inversed_switch_info[k] = input_node['inputs']['value']
                    else:
                        logging.warning(f"\n##### ##### #####\n[Impact Pack] {cls}: For the 'select' operation, only 'select_index' of the 'ImpactInversedSwitch', which is not an input, or 'ImpactInt' and 'Primitive' are allowed as inputs if 'select_on_prompt' is selected.\n##### ##### #####\n")
                else:
                    inversed_switch_info[k] = select_input

        elif cls in ['ImpactSwitch', 'LatentSwitch', 'SEGSSwitch', 'ImpactMakeImageList']:
            if 'sel_mode' in v['inputs'] and v['inputs']['sel_mode'] and 'select' in v['inputs']:
                select_input = v['inputs']['select']
                if isinstance(select_input, list) and len(select_input) == 2:
                    input_node = json_data['prompt'][select_input[0]]
                    if input_node['class_type'] == 'ImpactInt' and 'inputs' in input_node and 'value' in input_node['inputs']:
                        onprompt_switch_info[k] = input_node['inputs']['value']
                    if input_node['class_type'] == 'ImpactSwitch' and 'inputs' in input_node and 'select' in input_node['inputs']:
                        if isinstance(input_node['inputs']['select'], int):
                            onprompt_switch_info[k] = input_node['inputs']['select']
                        else:
                            logging.warning(f"\n##### ##### #####\n[Impact Pack] {cls}: For the 'select' operation, only 'select_index' of the 'ImpactSwitch', which is not an input, or 'ImpactInt' and 'Primitive' are allowed as inputs if 'select_on_prompt' is selected.\n##### ##### #####\n")
                else:
                    onprompt_switch_info[k] = select_input

                if k in onprompt_switch_info and f'input{onprompt_switch_info[k]}' not in v['inputs']:
                    disabled_switch.add(k)

        elif cls == 'ImpactConditionalBranchSelMode':
            if 'sel_mode' in v['inputs'] and v['inputs']['sel_mode'] and 'cond' in v['inputs']:
                cond_input = v['inputs']['cond']
                if isinstance(cond_input, list) and len(cond_input) == 2:
                    input_node = json_data['prompt'][cond_input[0]]
                    if (input_node['class_type'] == 'ImpactValueReceiver' and 'inputs' in input_node
                            and 'value' in input_node['inputs'] and 'typ' in input_node['inputs']):
                        if 'BOOLEAN' == input_node['inputs']['typ']:
                            try:
                                onprompt_cond_branch_info[k] = input_node['inputs']['value'].lower() == "true"
                            except Exception:
                                pass
                else:
                    onprompt_cond_branch_info[k] = cond_input

    unused_inversed_switches = set(inversed_switch_info)
    for k, v in json_data['prompt'].items():
        disable_targets = set()

        for kk, vv in v['inputs'].items():
            if isinstance(vv, list) and len(vv) == 2:
                if vv[0] in inversed_switch_info:
                    if vv[1] + 1 != inversed_switch_info[vv[0]]:
                        disable_targets.add(kk)
                    else:
                        unused_inversed_switches.discard(vv[0])

                if vv[0] in disabled_switch:
                    disable_targets.add(kk)

        if k in onprompt_switch_info:
            selected_slot_name = f"input{onprompt_switch_info[k]}"
            for kk, vv in v['inputs'].items():
                if kk != selected_slot_name and kk.startswith('input'):
                    disable_targets.add(kk)

        if k in onprompt_cond_branch_info:
            selected_slot_name = "tt_value" if onprompt_cond_branch_info[k] else "ff_value"
            for kk, vv in v['inputs'].items():
                if kk in ['tt_value', 'ff_value'] and kk != selected_slot_name:
                    disable_targets.add(kk)

        for kk in disable_targets:
            del v['inputs'][kk]

    for target in unused_inversed_switches:
        json_data['prompt'][target]['inputs'].pop('input', None)


def onprompt_for_pickers(json_data):
    detected_pickers = set()

    for k, v in json_data['prompt'].items():
        if 'class_type' not in v:
            continue

        cls = v['class_type']
        if cls == 'ImpactSEGSPicker':
            detected_pickers.add(k)

    keys_to_remove = [key for key in segs_picker_map if key not in detected_pickers]
    for key in keys_to_remove:
        del segs_picker_map[key]


def gc_preview_bridge_cache(json_data):
    prompt_keys = json_data['prompt'].keys()

    for key in list(core.preview_bridge_cache.keys()):
        if key not in prompt_keys:
            del core.preview_bridge_cache[key]

    for key in list(core.preview_bridge_last_mask_cache.keys()):
        if key not in prompt_keys:
            del core.preview_bridge_last_mask_cache[key]


def workflow_imagereceiver_update(json_data):
    prompt = json_data['prompt']

    for v in prompt.values():
        if 'class_type' in v and v['class_type'] == 'ImageReceiver':
            if v['inputs']['save_to_workflow']:
                v['inputs']['image'] = "#DATA"


def regional_sampler_seed_update(json_data):
    prompt = json_data['prompt']

    for k, v in prompt.items():
        if 'class_type' in v and v['class_type'] == 'RegionalSampler':
            seed_2nd_mode = v['inputs']['seed_2nd_mode']

            new_seed = None
            if seed_2nd_mode == 'increment':
                new_seed = v['inputs']['seed_2nd']+1
                if new_seed > 1125899906842624:
                    new_seed = 0
            elif seed_2nd_mode == 'decrement':
                new_seed = v['inputs']['seed_2nd']-1
                if new_seed < 0:
                    new_seed = 1125899906842624
            elif seed_2nd_mode == 'randomize':
                new_seed = random.randint(0, 1125899906842624)

            if new_seed is not None:
                PromptServer.instance.send_sync("impact-node-feedback", {"node_id": k, "widget_name": "seed_2nd", "type": "INT", "value": new_seed})


def find_input_value(input_node, prompt, input_type=int, input_keys=('value',)):
    input_val = None

    try:
        for n in input_keys:
            input_val = input_node['inputs'].get(n, None)
            if isinstance(input_val, input_type):
                break
            elif isinstance(input_val, list) and len(input_val):
                input_val = find_input_value(prompt[input_val[0]], prompt=prompt, input_type=input_type, input_keys=input_keys)
                if input_val is not None:
                    break
        
    except Exception as e :
        logging.warning(f"[Impact Pack] Error encountered on find {input_type} value - {e}")
    
    return input_val


def _constant_text(value, prompt):
    if isinstance(value, str):
        return value
    if not is_link(value) or type(value[1]) is not int or value[1] != 0:
        return None
    source = prompt.get(value[0], {})
    if source.get('class_type') not in ('PrimitiveString', 'PrimitiveStringMultiline'):
        return None
    text = source.get('inputs', {}).get('value')
    return text if isinstance(text, str) else None


def onprompt_populate_wildcards(json_data):
    prompt = json_data['prompt']

    updated_widget_values = {}
    for k, v in prompt.items():
        if 'class_type' in v and (v['class_type'] == 'ImpactWildcardEncode' or v['class_type'] == 'ImpactWildcardProcessor'):
            inputs = v['inputs']

            if isinstance(inputs['mode'], bool):
                if inputs['mode']:
                    new_mode = 'populate'
                else:
                    new_mode = 'fixed'

                inputs['mode'] = new_mode

            if inputs['mode'] == 'populate' and isinstance(inputs['populated_text'], str):
                wildcard_text = _constant_text(inputs['wildcard_text'], prompt)
                if wildcard_text is None:
                    logging.info("[Impact Pack] Node %s: wildcard_text requires text or a core string constant. "
                                 "Connect runtime text to populated_text.", k)
                    continue

                if isinstance(inputs['seed'], list):
                    try:
                        input_node = prompt[inputs['seed'][0]]
                        if input_node['class_type'] == 'ImpactInt':
                            input_seed = int(input_node['inputs']['value'])
                        elif input_node['class_type'] == 'Seed (rgthree)':
                            input_seed = int(input_node['inputs']['seed'])
                        else:
                            input_seed = find_input_value(input_node, prompt=prompt, input_type=int, input_keys=('int', 'seed', 'value'))
                            if input_seed is None:
                                logging.info(f"[Impact Pack] Only `ImpactInt`, `Seed (rgthree)` and `Primitive` Node are allowed as the seed for '{v['class_type']}'. It will be ignored. ")
                                continue
                    except Exception:
                        continue
                else:
                    input_seed = int(inputs['seed'])

                inputs['populated_text'] = impact.wildcards.process(wildcard_text, input_seed)
                inputs['mode'] = 'reproduce'

                PromptServer.instance.send_sync("impact-node-feedback", {"node_id": k, "widget_name": "populated_text", "type": "STRING", "value": inputs['populated_text']})
                updated_widget_values[k] = inputs['populated_text']

            populated_text = _constant_text(inputs['populated_text'], prompt)
            if isinstance(inputs['seed'], int) and populated_text is not None:
                if impact.wildcards.is_static_text(populated_text):
                    inputs['seed'] = 0
            elif isinstance(inputs['seed'], int):
                seed = impact.wildcards.recorded_static_seed(prompt, k)
                if seed is not None:
                    inputs['seed'] = seed

            if inputs['mode'] == 'reproduce':
                PromptServer.instance.send_sync("impact-node-feedback", {"node_id": k, "widget_name": "mode", "type": "STRING", "value": 'populate'})



    match json_data:
        case {"extra_data": {"extra_pnginfo": {"workflow": {"nodes": nodes}}}}:
            for node in nodes:
                match node:
                    case {"id": id, "widgets_values": widgets_values}:
                        key = str(id)
                        if key in updated_widget_values:
                            widgets_values[1] = updated_widget_values[key]
                            widgets_values[2] = "reproduce"
                            if "widgets_values_named" in node:
                                node["widgets_values_named"].update(
                                    populated_text=updated_widget_values[key], mode="reproduce")


def onprompt_for_preview_window(json_data):
    match json_data:
        case {"extra_data": {"extra_pnginfo": {"workflow": {"nodes": nodes} as workflow}}}:
            subgraphs = {subgraph["id"]: subgraph["nodes"] for subgraph in workflow.get("definitions", {}).get("subgraphs", [])}
            for prompt_id, prompt_node in json_data["prompt"].items():
                inside = nodes
                for node_id in prompt_id.split(":"):
                    node = next((node for node in inside if str(node["id"]) == node_id), {})
                    inside = subgraphs.get(node.get("type"), [])
                if node.get("properties", {}).get(impact_sampling.PREVIEW_WINDOW):
                    prompt_node.setdefault("_meta", {})[impact_sampling.PREVIEW_WINDOW] = True


def onprompt_for_remote(json_data):
    prompt = json_data['prompt']

    for v in prompt.values():
        if 'class_type' in v:
            cls = v['class_type']
            if cls == 'ImpactRemoteBoolean' or cls == 'ImpactRemoteInt':
                inputs = v['inputs']
                node_id = str(inputs['node_id'])

                if node_id not in prompt:
                    continue

                target_inputs = prompt[node_id]['inputs']

                widget_name = inputs['widget_name']
                if widget_name in target_inputs:
                    widget_type = None
                    if cls == 'ImpactRemoteBoolean' and isinstance(target_inputs[widget_name], bool):
                        widget_type = 'BOOLEAN'

                    elif cls == 'ImpactRemoteInt' and isinstance(target_inputs[widget_name], (int, float)) and not isinstance(target_inputs[widget_name], bool):
                        widget_type = 'INT'

                    if widget_type is None:
                        continue

                    target_inputs[widget_name] = inputs['value']
                    PromptServer.instance.send_sync("impact-node-feedback", {"node_id": node_id, "widget_name": widget_name, "type": widget_type, "value": inputs['value']})


def onprompt(json_data):
    # ComfyUI calls the handlers with every POST /prompt, and refuses one without a prompt afterwards
    if 'prompt' not in json_data:
        return json_data

    try:
        onprompt_for_remote(json_data)
        onprompt_for_switch(json_data)
        onprompt_for_pickers(json_data)
        onprompt_populate_wildcards(json_data)
        onprompt_for_preview_window(json_data)
        gc_preview_bridge_cache(json_data)
        workflow_imagereceiver_update(json_data)
        regional_sampler_seed_update(json_data)
        core.current_prompt = json_data
    except Exception:
        logging.exception("[Impact Pack] ComfyUI-Impact-Pack: Error on prompt - several features will not work.")

    return json_data


PromptServer.instance.add_on_prompt_handler(onprompt)
