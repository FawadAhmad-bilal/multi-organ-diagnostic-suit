import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import matplotlib


def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    grad_model = keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_output, preds = grad_model(img_array)
        if pred_index is None:
            pred_index = int(tf.argmax(preds[0]))
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, conv_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_output = conv_output[0]
    heatmap = conv_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), pred_index


def overlay_heatmap(original_img, heatmap, alpha=0.6, colormap="jet", threshold=0.4):
    original_img = np.uint8(original_img)

    # grayscale ho to 3 channel bana do
    if original_img.ndim == 2:
        original_img = np.stack([original_img] * 3, axis=-1)

    h, w = original_img.shape[:2]

    # heatmap ko smooth resize karo
    heat_img = Image.fromarray(np.uint8(255 * heatmap)).resize((w, h), Image.BICUBIC)
    heat = np.array(heat_img) / 255.0

    # colors
    cmap = matplotlib.colormaps[colormap]
    colored = cmap(heat)[..., :3] * 255

    # sirf threshold ke upar wali jagah color hogi (soft blend)
    weight = np.clip((heat - threshold) / (1 - threshold), 0, 1)
    weight = (weight * alpha)[..., np.newaxis]

    out = original_img * (1 - weight) + colored * weight
    return np.clip(out, 0, 255).astype("uint8")
