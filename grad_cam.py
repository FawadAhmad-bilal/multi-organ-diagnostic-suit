import numpy as np
import streamlit as st
from PIL import Image
import matplotlib


def _prepare(original_img, heatmap, colormap):
    original_img = np.uint8(original_img)
    if original_img.ndim == 2:
        original_img = np.stack([original_img] * 3, axis=-1)

    h, w = original_img.shape[:2]
    heat_img = Image.fromarray(np.uint8(255 * heatmap)).resize((w, h), Image.BICUBIC)
    heat = np.array(heat_img) / 255.0

    cmap = matplotlib.colormaps[colormap]
    colored = cmap(heat)[..., :3] * 255
    return original_img, heat, colored


def overlay_heatmap(original_img, heatmap, alpha=0.6, colormap="jet", threshold=0.4):
    original_img, heat, colored = _prepare(original_img, heatmap, colormap)
    weight = np.clip((heat - threshold) / (1 - threshold), 0, 1)
    weight = (weight * alpha)[..., np.newaxis]
    out = original_img * (1 - weight) + colored * weight
    return np.clip(out, 0, 255).astype("uint8")


def describe_focus(heat, level=0.6):
    h, w = heat.shape
    ys, xs = np.where(heat >= level)
    if len(ys) == 0:
        return "Koi strong focus area nahi mila.", 0.0

    percent = 100 * len(ys) / (h * w)
    cy = ys.mean() / h
    cx = xs.mean() / w

    vertical = np.where(cy < 0.33, "upper", np.where(cy < 0.66, "middle", "lower"))
    horizontal = np.where(cx < 0.33, "left", np.where(cx < 0.66, "center", "right"))

    text = f"Model ka main focus **{vertical} {horizontal}** area mein hai."
    return text, percent


def render_gradcam_ui(original_img, heatmap, pred_label=None, confidence=None):
    st.markdown("### 🔥 Grad-CAM Explorer")

    c1, c2, c3 = st.columns(3)
    with c1:
        view = st.radio("View", ["Overlay", "Side by side", "Heatmap only"])
    with c2:
        alpha = st.slider("Opacity", 0.1, 1.0, 0.6, 0.05)
        threshold = st.slider("Sensitivity (kam = zyada area)", 0.0, 0.9, 0.4, 0.05)
    with c3:
        colormap = st.selectbox("Colors", ["jet", "inferno", "viridis", "magma", "hot"])

    img, heat, colored = _prepare(original_img, heatmap, colormap)
    overlay = overlay_heatmap(original_img, heatmap, alpha, colormap, threshold)

    if view == "Overlay":
        st.image(overlay, use_container_width=True, caption="Grad-CAM Overlay")
    elif view == "Heatmap only":
        st.image(np.uint8(colored), use_container_width=True, caption="Pure Heatmap")
    else:
        a, b, c = st.columns(3)
        a.image(img, use_container_width=True, caption="Original")
        b.image(np.uint8(colored), use_container_width=True, caption="Heatmap")
        c.image(overlay, use_container_width=True, caption="Overlay")

    # color legend
    gradient = np.linspace(0, 1, 256)[np.newaxis, :].repeat(18, axis=0)
    legend = matplotlib.colormaps[colormap](gradient)[..., :3]
    st.image(np.uint8(legend * 255), use_container_width=True)
    l1, l2 = st.columns(2)
    l1.caption("⬅️ Low importance")
    l2.markdown("<div style='text-align:right;font-size:0.8rem;opacity:0.7'>High importance ➡️</div>",
                unsafe_allow_html=True)

    # auto explanation
    text, percent = describe_focus(heat)
    st.info(text + f" Image ka approx **{percent:.1f}%** hissa high-focus hai.")

    if pred_label is not None and confidence is not None:
        st.markdown(f"**Prediction:** {pred_label} ({confidence * 100:.1f}%)")

    st.caption("🔴 Red/Yellow = model ne yahan sabse zyada dekha | 🔵 Blue/Dark = kam importance. "
               "Ye sirf visual explanation hai, medical diagnosis nahi.")
