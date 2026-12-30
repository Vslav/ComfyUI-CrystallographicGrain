import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE_CLASS = "PerceptualColorBalanceDtUCS";

const GRADING_FIELDS = [
    "saturation",
    "chroma",
    "vibrance",
    "brilliance",
    "sat_shadows",
    "sat_midtones",
    "sat_highlights",
    "hue_shift",
    "gamut_compress",
];

// darktable Uniform Color Space constants (matching dtucs.py exactly).
const L_NUM = 2.098883786377;
const L_HALF = 1.12426773749357;
const L_EXP = 0.631651345306265;
const L_INV_EXP = 1.5831518565279648;
const L_WHITE = L_NUM / (1.0 + L_HALF);

const C_SCALE = 15.932993652962535;
const C_L_EXP = 0.6523997524738018;
const C_M2_EXP = 0.6007557017508491;
const C_INV_EXP = 0.8322850678616855;
const B_EXP = 1.33654221029386;

const UV_FACTORS_U = 1.39656225667;
const UV_FACTORS_V = 1.4513954287;
const UV_HALF_U = 1.49217352929;
const UV_HALF_V = 1.52488637914;

const D65_X = 0.3127266;
const D65_Y = 0.3290231;

function srgbToLinear(x) {
    return x <= 0.04045 ? x / 12.92 : Math.pow(Math.max((x + 0.055) / 1.055, 0.0), 2.4);
}

function linearToSrgb(x) {
    const xs = Math.max(x, 0.0);
    return xs <= 0.0031308 ? xs * 12.92 : 1.055 * Math.pow(xs, 1.0 / 2.4) - 0.055;
}

function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
}

function precomputeDtucs(imageData) {
    const { width, height, data } = imageData;
    const count = width * height;
    const jArr = new Float32Array(count);
    const cArr = new Float32Array(count);
    const hArr = new Float32Array(count);
    const isBlack = new Uint8Array(count);

    for (let i = 0; i < count; i++) {
        const p = i * 4;
        const r = srgbToLinear(data[p] / 255.0);
        const g = srgbToLinear(data[p + 1] / 255.0);
        const b = srgbToLinear(data[p + 2] / 255.0);

        const xVal = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b;
        const yVal = Math.max(0.2126729 * r + 0.7151522 * g + 0.0721750 * b, 0.0);
        const zVal = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b;

        if (yVal <= 1e-7) {
            isBlack[i] = 1;
            continue;
        }

        const sSum = xVal + yVal + zVal;
        const cx = sSum > 1e-7 ? xVal / sSum : D65_X;
        const cy = sSum > 1e-7 ? yVal / sSum : D65_Y;

        const uNum = -0.783941002840055 * cx + 0.277512987809202 * cy + 0.153836578598858;
        const vNum = 0.745273540913283 * cx - 0.205375866083878 * cy - 0.165478376301988;
        const denom = Math.max(0.318707282433486 * cx + 2.16743692732158 * cy + 0.291320554395942, 1e-6);

        const u = uNum / denom;
        const v = vNum / denom;

        const uStar = (UV_FACTORS_U * u) / (Math.abs(u) + UV_HALF_U);
        const vStar = (UV_FACTORS_V * v) / (Math.abs(v) + UV_HALF_V);

        const up = -1.124983854323892 * uStar - 0.980483721769325 * vStar;
        const vp = 1.86323315098672 * uStar + 1.971853092390862 * vStar;

        const yHat = Math.pow(yVal, L_EXP);
        const lStar = (L_NUM * yHat) / (yHat + L_HALF);
        const m2 = Math.max(up * up + vp * vp, 0.0);

        jArr[i] = lStar / L_WHITE;
        cArr[i] = (C_SCALE * Math.pow(Math.max(lStar, 0.0), C_L_EXP) * Math.pow(m2, C_M2_EXP)) / L_WHITE;
        hArr[i] = Math.atan2(vp, up);
    }

    return {
        width,
        height,
        count,
        jArr,
        cArr,
        hArr,
        isBlack,
        origBytes: new Uint8ClampedArray(data),
        outBytes: new Uint8ClampedArray(data.length),
    };
}

function renderDtucs(cache, params, showOriginal) {
    if (showOriginal) {
        cache.outBytes.set(cache.origBytes);
        return cache.outBytes;
    }

    const { count, jArr, cArr, hArr, isBlack, outBytes, origBytes } = cache;
    const sat = Number(params.saturation) || 0;
    const chroma = Number(params.chroma) || 0;
    const vib = Number(params.vibrance) || 0;
    const bril = Number(params.brilliance) || 0;
    const satSh = Number(params.sat_shadows) || 0;
    const satMid = Number(params.sat_midtones) || 0;
    const satHi = Number(params.sat_highlights) || 0;
    const hueRad = ((Number(params.hue_shift) || 0) * Math.PI) / 180.0;
    const gamutCompress = Boolean(params.gamut_compress);

    const isNeutral =
        sat === 0 && chroma === 0 && vib === 0 && bril === 0 &&
        satSh === 0 && satMid === 0 && satHi === 0 && hueRad === 0;

    if (isNeutral) {
        outBytes.set(origBytes);
        return outBytes;
    }

    const hasTonal = satSh !== 0 || satMid !== 0 || satHi !== 0;
    const chromaMul = Math.max(1.0 + chroma, 0.0);
    const brilMul = Math.max(1.0 + bril, 0.0);

    for (let i = 0; i < count; i++) {
        const p = i * 4;
        if (isBlack[i]) {
            outBytes[p] = 0;
            outBytes[p + 1] = 0;
            outBytes[p + 2] = 0;
            outBytes[p + 3] = 255;
            continue;
        }

        let jVal = jArr[i];
        let cVal = cArr[i] * chromaMul;
        let hVal = hArr[i] + hueRad;

        let bVal = jVal * (Math.pow(Math.max(cVal, 0.0), B_EXP) + 1.0);
        let sVal = bVal > 1e-7 ? cVal / bVal : 0.0;

        if (vib !== 0) {
            const sNorm = clamp(sVal / 0.85, 0.0, 1.0);
            sVal *= Math.max(1.0 + vib * (1.0 - sNorm), 0.0);
        }

        if (sat !== 0 || hasTonal) {
            let localSat = sat;
            if (hasTonal) {
                const jc = clamp(jVal, 0.0, 1.0);
                const invJc = 1.0 - jc;
                localSat += satSh * invJc * invJc + satMid * (4.0 * jc * invJc) + satHi * jc * jc;
            }
            sVal *= Math.max(1.0 + localSat, 0.0);
        }

        bVal *= brilMul;

        const cOut = Math.max(sVal * bVal, 0.0);
        const jOut = bVal / (Math.pow(cOut, B_EXP) + 1.0);

        const lStar = clamp(jOut * L_WHITE, 0.0, L_NUM - 1e-5);
        let cx = D65_X;
        let cy = D65_Y;

        if (lStar > 1e-7) {
            const denomC = Math.max(C_SCALE * Math.pow(lStar, C_L_EXP), 1e-7);
            const mVal = clamp(Math.pow(Math.max((cOut * L_WHITE) / denomC, 0.0), C_INV_EXP), 0.0, 0.15);

            const up = mVal * Math.cos(hVal);
            const vp = mVal * Math.sin(hVal);

            const uStar = -5.037522385190711 * up - 2.504856328185843 * vp;
            const vStar = 4.760029407436461 * up + 2.874012963239247 * vp;

            const uDen = Math.min(Math.abs(uStar) - UV_FACTORS_U, -1e-4);
            const vDen = Math.min(Math.abs(vStar) - UV_FACTORS_V, -1e-4);
            const u = (-UV_HALF_U * uStar) / uDen;
            const v = (-UV_HALF_V * vStar) / vDen;

            const xNum = 0.167171472114775 * u + 0.141299802443708 * v - 0.00801531300850582;
            const yNum = -0.150959086409163 * u - 0.155185060382272 * v - 0.00843312433578007;
            const zDen = 0.940254742367256 * u + v - 0.0256325967652889;

            if (Math.abs(zDen) > 1e-6) {
                cx = xNum / zDen;
                cy = yNum / zDen;
            }
        }

        const yOut = Math.pow(Math.max((L_HALF * lStar) / (L_NUM - lStar), 0.0), L_INV_EXP);
        const safeCy = Math.max(cy, 1e-6);
        const scale = yOut / safeCy;
        const xOut = cx * scale;
        const zOut = (1.0 - cx - cy) * scale;

        let rLin = 3.2404542 * xOut - 1.5371385 * yOut - 0.4985314 * zOut;
        let gLin = -0.9692660 * xOut + 1.8760108 * yOut + 0.0415560 * zOut;
        let bLin = 0.0556434 * xOut - 0.2040259 * yOut + 1.0572252 * zOut;

        if (gamutCompress) {
            const minC = Math.min(rLin, gLin, bLin);
            if (minC < 0.0) {
                const yL = Math.max(0.2126729 * rLin + 0.7151522 * gLin + 0.0721750 * bLin, 0.0);
                const t = clamp(yL / Math.max(yL - minC, 1e-6), 0.0, 1.0);
                rLin = yL + t * (rLin - yL);
                gLin = yL + t * (gLin - yL);
                bLin = yL + t * (bLin - yL);
            }
        }

        outBytes[p] = clamp(Math.round(linearToSrgb(clamp(rLin, 0.0, 1.0)) * 255.0), 0, 255);
        outBytes[p + 1] = clamp(Math.round(linearToSrgb(clamp(gLin, 0.0, 1.0)) * 255.0), 0, 255);
        outBytes[p + 2] = clamp(Math.round(linearToSrgb(clamp(bLin, 0.0, 1.0)) * 255.0), 0, 255);
        outBytes[p + 3] = 255;
    }

    return outBytes;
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

const activeNodes = new Map();

app.registerExtension({
    name: "ComfyUI.PerceptualColorBalanceDtUCS.LivePreview",

    setup() {
        api.addEventListener("dtucs.source_updated", (event) => {
            const nodeId = String(event?.detail?.node_id ?? "");
            const controller = activeNodes.get(nodeId);
            if (controller) {
                controller.fetchSource();
            }
        });
    },

    async nodeCreated(node) {
        if (node?.comfyClass !== NODE_CLASS || node.__dtucsPreviewBound) return;
        node.__dtucsPreviewBound = true;

        const container = document.createElement("div");
        container.style.cssText =
            "display:flex;flex-direction:column;gap:6px;width:100%;padding:4px 0;box-sizing:border-box;";

        const canvas = document.createElement("canvas");
        canvas.style.cssText =
            "width:100%;height:auto;max-height:280px;object-fit:contain;border-radius:6px;background:#111;display:block;";
        canvas.width = 320;
        canvas.height = 180;

        const bar = document.createElement("div");
        bar.style.cssText = "display:flex;align-items:center;justify-content:space-between;gap:6px;font-size:11px;color:#aaa;";

        const status = document.createElement("span");
        status.textContent = "Run once to load live preview";

        const btnGroup = document.createElement("div");
        btnGroup.style.cssText = "display:flex;gap:4px;";

        const makeBtn = (label) => {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.textContent = label;
            btn.style.cssText =
                "padding:2px 7px;font-size:11px;border-radius:4px;border:1px solid #444;background:#2a2a2a;color:#ddd;cursor:pointer;";
            return btn;
        };

        const toggleBtn = makeBtn("Original");
        const resetBtn = makeBtn("Reset");
        btnGroup.append(toggleBtn, resetBtn);
        bar.append(status, btnGroup);
        container.append(canvas, bar);

        const domWidget = node.addDOMWidget?.("dtucs_live_preview", "preview", container, {
            serialize: false,
            hideOnZoom: false,
        });
        if (domWidget) {
            domWidget.computeSize = (width) => [width, 220];
        }

        const ctx = canvas.getContext("2d");
        let cache = null;
        let showOriginal = false;
        let rafPending = false;

        const readParams = () => {
            const out = {};
            for (const field of GRADING_FIELDS) {
                const w = node.widgets?.find((item) => item.name === field);
                if (w) out[field] = w.value;
            }
            return out;
        };

        const scheduleRender = () => {
            if (!cache || rafPending) return;
            rafPending = true;
            requestAnimationFrame(() => {
                rafPending = false;
                if (!cache || !ctx) return;
                const bytes = renderDtucs(cache, readParams(), showOriginal);
                const imgData = new ImageData(bytes, cache.width, cache.height);
                ctx.putImageData(imgData, 0, 0);
            });
        };

        const fetchSource = async () => {
            try {
                const url = `/dtucs/source/${encodeURIComponent(String(node.id))}?t=${Date.now()}`;
                const res = await api.fetchApi(url);
                if (!res.ok) return;
                const blob = await res.blob();
                const bmp = await createImageBitmap(blob);

                canvas.width = bmp.width;
                canvas.height = bmp.height;
                ctx.drawImage(bmp, 0, 0);
                const rawData = ctx.getImageData(0, 0, bmp.width, bmp.height);
                bmp.close?.();

                cache = precomputeDtucs(rawData);
                status.textContent = showOriginal ? "Live: Original" : "Live: Graded (dtUCS)";
                scheduleRender();
                node.setDirtyCanvas?.(true, true);
            } catch (err) {
                console.warn("[dtUCS LivePreview] Failed to load source:", err);
            }
        };

        toggleBtn.addEventListener("click", () => {
            showOriginal = !showOriginal;
            toggleBtn.textContent = showOriginal ? "Graded" : "Original";
            toggleBtn.style.background = showOriginal ? "#5a3d1f" : "#2a2a2a";
            if (cache) status.textContent = showOriginal ? "Live: Original" : "Live: Graded (dtUCS)";
            scheduleRender();
        });

        resetBtn.addEventListener("click", () => {
            for (const field of GRADING_FIELDS) {
                const w = node.widgets?.find((item) => item.name === field);
                if (!w) continue;
                setWidgetValue(node, w, field === "gamut_compress" ? true : 0.0);
            }
            scheduleRender();
        });

        for (const field of GRADING_FIELDS) {
            const w = node.widgets?.find((item) => item.name === field);
            if (!w) continue;
            const origCb = w.callback;
            w.callback = function (...args) {
                const res = origCb?.apply(this, args);
                scheduleRender();
                return res;
            };
        }

        const register = () => {
            if (node.id !== undefined && node.id !== -1) {
                activeNodes.set(String(node.id), { fetchSource });
                fetchSource();
            }
        };

        register();
        const origOnAdded = node.onAdded;
        node.onAdded = function (...args) {
            const res = origOnAdded?.apply(this, args);
            register();
            return res;
        };

        const origOnRemoved = node.onRemoved;
        node.onRemoved = function (...args) {
            activeNodes.delete(String(node.id));
            return origOnRemoved?.apply(this, args);
        };
    },
});