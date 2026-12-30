import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE_CLASS = "CrystallographicFilmGrain";
const PRESET_ROUTE = "/crystallographic_grain/presets";

const EMULSION_FIELDS = [
    "filling",
    "grain_size",
    "layers",
    "size_variability",
    "channel_correlation",
    "grain_colorfulness",
    "softness",
];

let presetsCache = null;
let presetsPromise = null;

async function loadPresets() {
    if (presetsCache) return presetsCache;
    if (!presetsPromise) {
        presetsPromise = api
            .fetchApi(PRESET_ROUTE)
            .then((res) => (res.ok ? res.json() : null))
            .then((data) => {
                if (data && typeof data === "object") {
                    presetsCache = data;
                }
                return presetsCache;
            })
            .catch((err) => {
                console.warn("[CrystallographicFilmGrain] Failed to load presets:", err);
                presetsPromise = null;
                return null;
            });
    }
    return presetsPromise;
}

function setWidgetValue(node, widget, value) {
    if (!widget) return;
    if (typeof widget.setValue === "function") {
        widget.setValue(value, { node, canvas: app.canvas });
    } else {
        const oldValue = widget.value;
        widget.value = value;
        widget.callback?.call(widget, value, app.canvas, node);
        node.onWidgetChanged?.(widget.name, value, oldValue, widget);
    }
}

function applyPresetData(node, presetName, presets, state) {
    const cfg = presets?.[presetName];
    if (!cfg || !node.widgets) return;

    state.applying = true;
    try {
        for (const field of EMULSION_FIELDS) {
            if (!(field in cfg)) continue;
            const widget = node.widgets.find((w) => w.name === field);
            if (widget) {
                setWidgetValue(node, widget, cfg[field]);
            }
        }
    } finally {
        state.applying = false;
    }

    node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
    name: "ComfyUI.CrystallographicFilmGrain.Presets",

    async setup() {
        await loadPresets();
    },

    async nodeCreated(node) {
        if (node?.comfyClass !== NODE_CLASS) return;
        if (!node.widgets?.length || node.__cfgPresetBound) return;
        node.__cfgPresetBound = true;

        const state = { applying: false };
        const presetWidget = node.widgets.find((w) => w.name === "preset");
        if (!presetWidget) return;

        // Apply preset values to all emulsion sliders when the dropdown changes.
        const origPresetCallback = presetWidget.callback;
        presetWidget.callback = function (value, ...rest) {
            const result = origPresetCallback?.call(this, value, ...rest);

            if (!state.applying && value && value !== "Custom") {
                if (presetsCache) {
                    applyPresetData(node, value, presetsCache, state);
                } else {
                    loadPresets().then((presets) => {
                        if (presets && presetWidget.value === value) {
                            applyPresetData(node, value, presets, state);
                        }
                    });
                }
            }

            return result;
        };

        // Switch preset to "Custom" whenever the user manually edits an emulsion slider.
        for (const field of EMULSION_FIELDS) {
            const widget = node.widgets.find((w) => w.name === field);
            if (!widget) continue;

            const origCallback = widget.callback;
            widget.callback = function (value, ...rest) {
                const result = origCallback?.call(this, value, ...rest);

                if (!state.applying && presetWidget.value !== "Custom") {
                    state.applying = true;
                    try {
                        setWidgetValue(node, presetWidget, "Custom");
                    } finally {
                        state.applying = false;
                    }
                    node.setDirtyCanvas?.(true, true);
                }

                return result;
            };
        }
    },
});