import cv2
import numpy as np
import tensorflow as tf
import gradio as gr
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.densenet import preprocess_input

# 1. Load your best saved model
MODEL_PATH = "best_densenet_stage2.keras"  # Update if stage 3 was better
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

model = load_model(MODEL_PATH)

# Split into conv extractor + head for Grad-CAM
base = model.get_layer("densenet121")
last_conv = base.get_layer("relu")
conv_model = tf.keras.Model(base.input, last_conv.output)

head_in = tf.keras.Input(shape=last_conv.output.shape[1:])
h = head_in
for layer in model.layers[2:]:
    h = layer(h)
head_model = tf.keras.Model(head_in, h)

def crop_brain_contour(img_rgb):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)[1]
    thresh = cv2.erode(thresh, None, iterations=2)
    thresh = cv2.dilate(thresh, None, iterations=2)
    cnts, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return img_rgb
    c = max(cnts, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    return img_rgb[y:y+h, x:x+w]

def predict_with_gradcam(image_rgb):
    if image_rgb is None:
        return {}, None

    # Preprocess (same pipeline as training)
    cropped = crop_brain_contour(image_rgb)
    resized = cv2.resize(cropped, (224, 224), interpolation=cv2.INTER_AREA)
    inp = preprocess_input(np.expand_dims(resized.astype(np.float32), axis=0))

    # Forward pass + Grad-CAM
    with tf.GradientTape() as tape:
        conv_outputs = conv_model(inp, training=False)
        tape.watch(conv_outputs)
        preds = head_model(conv_outputs, training=False)
        pred_idx = tf.argmax(preds[0])
        class_channel = preds[:, pred_idx]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.squeeze(conv_outputs[0] @ pooled_grads[..., tf.newaxis])
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    heatmap = heatmap.numpy()

    # Superimpose heatmap on cropped 224x224 MRI
    heatmap_resized = cv2.resize(heatmap, (224, 224))
    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    overlay = np.uint8(resized * 0.6 + heatmap_color * 0.4)

    probs = {CLASS_NAMES[i]: float(preds[0][i]) for i in range(len(CLASS_NAMES))}
    return probs, overlay

demo = gr.Interface(
    fn=predict_with_gradcam,
    inputs=gr.Image(type="numpy", label="Upload Brain MRI"),
    outputs=[
        gr.Label(num_top_classes=4, label="Predicted Class & Probabilities"),
        gr.Image(type="numpy", label="Grad-CAM Overlay (Cropped 224×224)")
    ],
    title="Brain Tumor MRI Classifier — DenseNet121 (Groupe B)",
    description="Upload a brain MRI scan to get the predicted tumor class, class probabilities, and Grad-CAM explainability map."
)

if __name__ == "__main__":
    demo.launch()