import { app } from "../../scripts/app.js";

const SELECT = "Select a preset to fill in the resolutions";
const PRESETS = {
    "SD1.5": "512x512\n512x640\n640x512\n512x768\n768x512",
    "SDXL": "1024x1024\n1152x896\n896x1152\n1216x832\n832x1216\n1344x768\n768x1344\n1536x640\n640x1536",
    "FLUX Kontext": "1024x1024\n1104x944\n944x1104\n1184x880\n880x1184\n1248x832\n832x1248\n1328x800\n800x1328\n1392x752\n752x1392\n1456x720\n720x1456\n1504x688\n688x1504\n1568x672\n672x1568",
    "Qwen-Image": "1328x1328\n1472x1104\n1104x1472\n1584x1056\n1056x1584\n1664x928\n928x1664",
    "Z-Image": "1024x1024\n1152x896\n896x1152\n1152x864\n864x1152\n1248x832\n832x1248\n1280x720\n720x1280\n1344x576\n576x1344",
    "HiDream-I1": "1024x1024\n1168x880\n880x1168\n1248x832\n832x1248\n1360x768\n768x1360",
    "CoreML 512x512": "512x512",
    "CoreML 512x768": "512x768",
    "CoreML 768x512": "768x512",
    "CoreML 768x768": "768x768",
};

app.registerExtension({
    name: "Comfy.Impact.SamplingSize",

    nodeCreated(node) {
        if (node.comfyClass !== "SamplingSizeDetailerHookProvider") return;

        const resolutions = node.widgets.find(widget => widget.name === "resolutions");
        const preset = node.addWidget("combo", "preset", SELECT, value => {
            if (value in PRESETS) resolutions.value = PRESETS[value];
            preset.value = SELECT;
        }, { values: [SELECT, ...Object.keys(PRESETS)], serialize: false });
    },
});
