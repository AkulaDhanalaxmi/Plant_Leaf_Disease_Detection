"""Plant Leaf Disease Classifier - Gradio app (YOLO classification model)."""
import os
import gradio as gr
from ultralytics import YOLO

WEIGHTS = os.environ.get("WEIGHTS", "models/best.pt")
IMG_SIZE = 224
model = YOLO(WEIGHTS) if os.path.exists(WEIGHTS) else None


def predict(image):
    if model is None:
        raise gr.Error(f"Model file not found: {WEIGHTS}. Copy your trained best.pt into the models/ folder (see README).")
    if image is None:
        raise gr.Error("Please upload an image.")
    r = model.predict(source=image, imgsz=IMG_SIZE, verbose=False)[0]
    names = r.names
    probs = r.probs.data.tolist()
    return {names[i].replace("_", " "): float(p) for i, p in enumerate(probs)}


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload a leaf photo"),
    outputs=gr.Label(num_top_classes=5, label="Prediction"),
    title="Plant Leaf Disease Classifier",
    description="Upload a leaf image to detect the disease. Model: YOLO classification (Ultralytics).",
)

if __name__ == "__main__":
    demo.launch()
