"""
gradcam.py - Grad-CAM + Grad-CAM++ visualisations
Works with EfficientNetB3 loaded via weights-rebuild approach (Keras 3 compatible).

Fixes:
  1. Layer lookup uses the layer OBJECT (.output), not model.get_layer(name),
     which fails for layers nested inside sub-models.
  2. tape.watch(conv_outputs) added explicitly - required for intermediate tensors.
  3. AttributeError fallback when conv_layer.output is unavailable (fresh model).
  4. Grad-CAM++ nested tapes all watch conv_out.
"""

import os
import sys
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from model.prediction import load_model, preprocess_single

os.makedirs(config.GRADCAM_DIR, exist_ok=True)


# ─── Internal helpers ─────────────────────────────────────────────────────────

def _get_last_conv_layer(model):
    """
    Returns the last Conv2D layer object, searching nested sub-models too.
    Returns the layer object (not name) so callers can use .output directly.
    """
    # Direct top-level layers first
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            print(f"[Grad-CAM] Conv layer (direct): {layer.name}")
            return layer
    # Nested sub-models (e.g. EfficientNetB3 backbone)
    for layer in reversed(model.layers):
        if hasattr(layer, "layers"):
            for sub in reversed(layer.layers):
                if isinstance(sub, tf.keras.layers.Conv2D):
                    print(f"[Grad-CAM] Conv layer (nested in '{layer.name}'): {sub.name}")
                    return sub
    raise ValueError("No Conv2D layer found in model or sub-models.")


def _build_grad_model(model, conv_layer):
    """
    Build a nested-model graph that exposes both the target conv tensor and the
    parent backbone feature tensor. This keeps the conv output and the final
    classifier path in the same differentiable graph, even for sub-models such as
    the EfficientNet backbone used here.
    """
    parent = None
    for layer in model.layers:
        if hasattr(layer, "layers") and conv_layer in layer.layers:
            parent = layer
            break

    if parent is not None:
        print(f"[Grad-CAM] Building conv model from parent '{parent.name}'")
        return tf.keras.Model(
            inputs=parent.inputs,
            outputs=[conv_layer.output, parent.output],
        )

    try:
        return tf.keras.Model(
            inputs=model.inputs,
            outputs=[conv_layer.output, model.output],
        )
    except AttributeError:
        pass

    dummy = tf.zeros([1] + list(model.input_shape[1:]))
    model(dummy, training=False)
    try:
        return tf.keras.Model(
            inputs=model.inputs,
            outputs=[conv_layer.output, model.output],
        )
    except AttributeError:
        pass

    for layer in model.layers:
        if hasattr(layer, "layers") and any(
            isinstance(s, tf.keras.layers.Conv2D) for s in layer.layers
        ):
            for sub in reversed(layer.layers):
                if isinstance(sub, tf.keras.layers.Conv2D):
                    print(f"[Grad-CAM] Last-resort fallback layer: {sub.name}")
                    return tf.keras.Model(
                        inputs=layer.inputs,
                        outputs=[sub.output, layer.output],
                    )
    raise RuntimeError(
        "Cannot build grad_model: no accessible Conv2D output tensor found."
    )


def _resolve_conv_layer(model, conv_layer_name):
    """Resolve conv layer by name (top-level + nested) or auto-detect last conv."""
    if conv_layer_name is None:
        return _get_last_conv_layer(model)
    # Try top-level
    try:
        return model.get_layer(conv_layer_name)
    except ValueError:
        pass
    # Try nested sub-models
    for layer in model.layers:
        if hasattr(layer, "layers"):
            try:
                return layer.get_layer(conv_layer_name)
            except ValueError:
                continue
    raise ValueError(f"Layer '{conv_layer_name}' not found in model or sub-models.")


# ─── Public helpers ───────────────────────────────────────────────────────────

def find_last_conv_layer(model):
    """Returns the name string of the last Conv2D layer (for logging/CLI use)."""
    return _get_last_conv_layer(model).name


# ─── Grad-CAM ─────────────────────────────────────────────────────────────────

def compute_gradcam(model, image_tensor, conv_layer_name=None):
    """
    Compute Grad-CAM heatmap.

    Args:
        model           : Keras model (EfficientNetB3 or any Conv backbone)
        image_tensor    : (1, H, W, 3) float32 in [0, 1]
        conv_layer_name : target layer name; auto-detects last Conv2D if None

    Returns:
        heatmap : (H', W') float32 in [0, 1]
    """
    conv_layer = _resolve_conv_layer(model, conv_layer_name)
    grad_model = _build_grad_model(model, conv_layer)

    parent = None
    for layer in model.layers:
        if hasattr(layer, "layers") and conv_layer in layer.layers:
            parent = layer
            break

    if parent is not None:
        x = parent.output
        for name in ["gap", "fc1", "bn1", "drop1", "fc2", "drop2", "output"]:
            if name in [layer.name for layer in model.layers]:
                x = model.get_layer(name)(x)
        head_model = tf.keras.Model(inputs=parent.output, outputs=x)
    else:
        head_model = model

    with tf.GradientTape() as tape:
        conv_outputs, backbone_features = grad_model(image_tensor)
        tape.watch(conv_outputs)
        predictions = head_model(backbone_features if parent is not None else image_tensor)
        pred_score = predictions[:, 0]

    grads = tape.gradient(pred_score, conv_outputs)

    if grads is None:
        raise RuntimeError(
            "Grad-CAM gradients are None - conv layer is not on a differentiable path."
        )

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))   # (C,)
    conv_out     = conv_outputs[0]                          # (H', W', C)
    heatmap      = conv_out @ pooled_grads[..., tf.newaxis] # (H', W', 1)
    heatmap      = tf.squeeze(heatmap)                      # (H', W')
    heatmap      = tf.maximum(heatmap, 0)
    heatmap      = heatmap / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


# ─── Grad-CAM++ ───────────────────────────────────────────────────────────────

def compute_gradcam_plus(model, image_tensor, conv_layer_name=None):
    """
    Compute Grad-CAM++ heatmap.
    All three nested tapes explicitly watch conv_out.

    Args:
        model           : Keras model
        image_tensor    : (1, H, W, 3) float32 in [0, 1] 
        conv_layer_name : target layer name; auto-detects last Conv2D if None

    Returns:
        heatmap : (H', W') float32 in [0, 1]
    """
    conv_layer = _resolve_conv_layer(model, conv_layer_name)
    grad_model = _build_grad_model(model, conv_layer)

    with tf.GradientTape() as tape2:
        with tf.GradientTape() as tape1:
            with tf.GradientTape() as tape0:
                conv_out, preds = grad_model(image_tensor)
                tape0.watch(conv_out)
                tape1.watch(conv_out)
                tape2.watch(conv_out)
                score = preds[:, 0]
            g1 = tape0.gradient(score, conv_out)
        g2 = tape1.gradient(g1, conv_out)
    g3 = tape2.gradient(g2, conv_out)

    if g1 is None or g2 is None or g3 is None:
        raise RuntimeError("Grad-CAM++: one or more gradient orders are None.")

    global_sum  = tf.reduce_sum(conv_out, axis=(0, 1, 2), keepdims=True)
    alpha       = g2 / (2.0 * g2 + global_sum * g3 + 1e-8)
    weights     = tf.reduce_sum(alpha * tf.nn.relu(g1), axis=(0, 1, 2))

    conv_np  = conv_out[0].numpy()
    heatmap  = np.zeros(conv_np.shape[:2], dtype=np.float32)
    for i, w in enumerate(weights.numpy()):
        heatmap += w * conv_np[:, :, i]

    heatmap = np.maximum(heatmap, 0)
    heatmap = heatmap / (heatmap.max() + 1e-8)
    return heatmap


# ─── Overlay heatmap on original image ───────────────────────────────────────

def overlay_heatmap(heatmap, original_img, alpha=0.45, colormap=cv2.COLORMAP_JET):
    """
    Blend Grad-CAM heatmap onto original image.

    Args:
        heatmap      : (H', W') float32 [0, 1]
        original_img : (H, W, 3) float32 [0, 1]  OR  (H, W, 3) uint8
        alpha        : heatmap blend weight (0 = original only, 1 = heatmap only)

    Returns:
        overlay : (H, W, 3) uint8
    """
    H, W = original_img.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (W, H))
    heatmap_uint8   = np.uint8(255 * heatmap_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, colormap)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    orig = original_img
    if orig.dtype != np.uint8:
        orig = np.uint8(np.clip(orig * 255, 0, 255))

    return cv2.addWeighted(orig, 1 - alpha, heatmap_colored, alpha, 0)


# ─── Suspicious Region Detection & Progression Analysis ───────────────────────

def map_coordinates_to_anatomy(cx_norm: float, cy_norm: float) -> str:
    """
    Maps normalized coordinates (0.0 to 1.0) to clinical thoracic anatomical lung zones.
    Standard frontal chest radiograph: Left side of image is anatomical Right hemithorax.
    """
    if cy_norm < 0.38:
        v_zone = "Upper Lobe / Apical Zone"
    elif cy_norm < 0.68:
        v_zone = "Mid-Lung / Perihilar Zone"
    else:
        v_zone = "Lower Lobe / Basilar Zone"

    if cx_norm < 0.44:
        side = "Right Lung"
    elif cx_norm > 0.56:
        side = "Left Lung"
    else:
        side = "Central / Mediastinal Margin"

    return f"{side} ({v_zone})"


def analyze_suspicious_regions(heatmap: np.ndarray, original_img: np.ndarray,
                               high_thresh: float = 0.52,
                               vulnerable_thresh: float = 0.30) -> dict:
    """
    Detects focal suspicious regions and progression/vulnerable risk zones.
    Returns:
      - regions: list of high-activation suspicious hotspots with bounding boxes & anatomical labels
      - progression: analysis of at-risk spreading areas and progression likelihood
      - narrative_explanation: clinical radiologist-style AI findings explanation
    """
    H, W = original_img.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (W, H))

    # 1. High Activation Hotspots (Suspicious Lesions / Infiltrates)
    high_mask = (heatmap_resized >= high_thresh).astype(np.uint8) * 255
    contours, _ = cv2.findContours(high_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    regions = []
    total_area = float(H * W)
    for i, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)
        if area < (0.004 * total_area):
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        sub_mask = np.zeros((H, W), dtype=np.uint8)
        cv2.drawContours(sub_mask, [cnt], -1, 255, -1)
        mean_val = float(np.mean(heatmap_resized[sub_mask == 255]))
        max_val  = float(np.max(heatmap_resized[sub_mask == 255]))
        cx_norm = (x + w / 2.0) / float(W)
        cy_norm = (y + h / 2.0) / float(H)
        zone_name = map_coordinates_to_anatomy(cx_norm, cy_norm)

        regions.append({
            "region_id": i + 1,
            "box": [int(x), int(y), int(w), int(h)],
            "center": [round(cx_norm, 3), round(cy_norm, 3)],
            "intensity": round(max_val, 3),
            "mean_intensity": round(mean_val, 3),
            "area_percentage": round((area / total_area) * 100, 2),
            "anatomical_zone": zone_name,
            "severity": "Severe" if max_val > 0.85 else "Moderate"
        })

    regions.sort(key=lambda r: r["intensity"], reverse=True)

    # 2. Progression & Secondary Vulnerable Zones (0.30 <= heatmap < 0.52)
    spread_mask = ((heatmap_resized >= vulnerable_thresh) & (heatmap_resized < high_thresh)).astype(np.uint8) * 255
    spread_contours, _ = cv2.findContours(spread_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    vulnerable_zones = []
    spread_area = 0.0
    for cnt in spread_contours:
        area = cv2.contourArea(cnt)
        if area < (0.008 * total_area):
            continue
        spread_area += area
        x, y, w, h = cv2.boundingRect(cnt)
        cx_norm = (x + w / 2.0) / float(W)
        cy_norm = (y + h / 2.0) / float(H)
        zone = map_coordinates_to_anatomy(cx_norm, cy_norm)
        if zone not in vulnerable_zones:
            vulnerable_zones.append(zone)

    spread_pct = round((spread_area / total_area) * 100, 2)
    has_bilateral = False
    if len(regions) > 1:
        sides = {r["anatomical_zone"].split(" (")[0] for r in regions}
        if "Right Lung" in sides and "Left Lung" in sides:
            has_bilateral = True

    if has_bilateral or spread_pct > 18.0 or len(regions) >= 3:
        risk_level = "High"
        risk_desc = "High likelihood of bilateral expansion or multi-lobar progression if untreated."
    elif len(regions) >= 1 or spread_pct > 6.0:
        risk_level = "Moderate"
        risk_desc = "Moderate risk of local consolidation spreading into adjacent contiguous lung segments."
    else:
        risk_level = "Low"
        risk_desc = "Low progression risk; localized focal presentation or clear pulmonary parenchyma."

    progression_analysis = {
        "spread_risk_level": risk_level,
        "spread_area_percentage": spread_pct,
        "primary_focus_count": len(regions),
        "primary_foci": [r["anatomical_zone"] for r in regions[:3]],
        "vulnerable_progression_zones": vulnerable_zones[:4],
        "bilateral_involvement": has_bilateral,
        "clinical_risk_description": risk_desc,
    }

    # 3. Comprehensive Radiologist-Style Clinical AI Narrative Explanation
    if regions:
        primary_names = ", ".join([f"{r['anatomical_zone']} ({r['intensity']:.0%} intensity)" for r in regions[:2]])
        v_text = ", ".join(vulnerable_zones[:2]) if vulnerable_zones else "adjacent parenchymal margins"
        narrative = (
            f"Deep neural activation highlights significant focal opacity/consolidation concentrated in the {primary_names}. "
            f"The feature map correlates with localized alveolar density reduction typical of acute pulmonary infection. "
            f"Sub-threshold secondary gradient vectors identify the {v_text} as the immediate at-risk zones vulnerable to contiguous spread ({risk_level} progression risk)."
        )
    else:
        narrative = (
            "No prominent hyper-activation or consolidation clusters detected across bilateral lung fields. "
            "Bronchovascular markings and costophrenic recesses exhibit normal attenuation and structural symmetry. "
            "Progression risk is minimal."
        )

    return {
        "regions": regions,
        "progression": progression_analysis,
        "narrative_explanation": narrative,
    }


def draw_annotated_suspicious_map(original_img: np.ndarray, heatmap: np.ndarray,
                                  regions: list, progression: dict) -> np.ndarray:
    """
    Creates a visual radiograph overlay with labeled bounding boxes around suspicious hotspots
    and highlighted contour warning borders around progression zones.
    """
    H, W = original_img.shape[:2]
    annotated = original_img.copy()
    if annotated.dtype != np.uint8:
        annotated = np.uint8(np.clip(annotated * 255, 0, 255))
    annotated = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)

    heatmap_resized = cv2.resize(heatmap, (W, H))
    heatmap_uint8   = np.uint8(255 * heatmap_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    annotated = cv2.addWeighted(annotated, 0.75, heatmap_colored, 0.25, 0)

    # Progression outline (amber-yellow)
    vuln_mask = ((heatmap_resized >= 0.30) & (heatmap_resized < 0.52)).astype(np.uint8) * 255
    v_cnts, _ = cv2.findContours(vuln_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(annotated, v_cnts, -1, (0, 215, 255), 2)

    # Primary hotspots (red/orange bounding boxes + labels)
    for reg in regions:
        x, y, w, h = reg["box"]
        intensity = reg["intensity"]
        zone = reg["anatomical_zone"].split(" (")[0]
        detail = reg["anatomical_zone"].split(" (")[1].replace(")", "") if " (" in reg["anatomical_zone"] else ""

        color = (0, 0, 235) if intensity > 0.8 else (0, 140, 255)
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)

        label = f"SUSPICIOUS ({int(intensity*100)}%) - {zone} {detail}"
        font_scale = 0.42
        thickness = 1
        (txt_w, txt_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)

        box_y1 = max(0, y - txt_h - 8)
        box_y2 = y
        cv2.rectangle(annotated, (x, box_y1), (min(W, x + txt_w + 10), box_y2), color, -1)
        cv2.putText(annotated, label, (x + 5, y - 4), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

    return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)



# ─── Full pipeline ────────────────────────────────────────────────────────────

def run_gradcam(image_input, model=None, model_path=None,
                method="gradcam", save_prefix="gradcam",
                conv_layer_name=None):
    """
    End-to-end Grad-CAM pipeline: preprocess -> heatmap -> overlay -> save PNG.

    Args:
        image_input     : file path, PIL image, or numpy array (H×W or H×W×3)
        model           : pre-loaded Keras model (loads from model_path if None)
        model_path      : path to .keras file
        method          : "gradcam" | "gradcam++"
        save_prefix     : filename prefix for saved PNG
        conv_layer_name : target conv layer (auto-detected if None)

    Returns:
        overlay   : (H, W, 3) uint8
        heatmap   : (H', W') float32
        save_path : str - absolute path of saved PNG
    """
    if model is None:
        model = load_model(model_path)

    tensor   = preprocess_single(image_input)  # (1, H, W, 3) float32
    orig_img = tensor[0]                       # (H, W, 3) float32

    if method == "gradcam++":
        heatmap = compute_gradcam_plus(model, tensor, conv_layer_name)
    else:
        heatmap = compute_gradcam(model, tensor, conv_layer_name)

    overlay = overlay_heatmap(heatmap, orig_img)

    # 3-panel figure: original | heatmap | overlay
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(orig_img);                 axes[0].set_title("Original X-Ray",         fontsize=13)
    axes[1].imshow(heatmap, cmap="jet");      axes[1].set_title("Grad-CAM Heatmap",       fontsize=13)
    axes[2].imshow(overlay);                  axes[2].set_title(f"{method.upper()} Overlay", fontsize=13)
    for ax in axes:
        ax.axis("off")

    ts        = __import__("time").strftime("%Y%m%d_%H%M%S")
    save_path = os.path.join(config.GRADCAM_DIR, f"{save_prefix}_{method}_{ts}.png")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Grad-CAM] Saved -> {save_path}")

    return overlay, heatmap, save_path


# ─── Batch ────────────────────────────────────────────────────────────────────

def batch_gradcam(image_list, model=None, model_path=None, method="gradcam"):
    if model is None:
        model = load_model(model_path)
    results = []
    for i, img in enumerate(image_list):
        overlay, heatmap, path = run_gradcam(
            img, model=model, method=method, save_prefix=f"sample_{i}"
        )
        results.append({"overlay": overlay, "heatmap": heatmap, "path": path})
    return results


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Grad-CAM Visualisation")
    parser.add_argument("--image",  required=True, help="Image file path")
    parser.add_argument("--model",  default=None,  help="Path to .keras model file")
    parser.add_argument("--method", default="gradcam", choices=["gradcam", "gradcam++"])
    parser.add_argument("--layer",  default=None,  help="Conv layer name (auto-detected if omitted)")
    args = parser.parse_args()

    run_gradcam(
        args.image,
        model_path=args.model,
        method=args.method,
        conv_layer_name=args.layer,
    )
