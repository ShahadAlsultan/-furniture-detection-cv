"""
Run BOTH detectors (RF-DETR / general-COCO, and the Roboflow furniture-only
model) on a fresh set of modern-furniture photos, side by side.

Run: python compare_modern_furniture.py
"""
import os
import glob
from dotenv import load_dotenv
import cv2
import supervision as sv
from PIL import Image
from rfdetr import RFDETRMedium
from rfdetr.assets.coco_classes import COCO_CLASSES
from inference_sdk import InferenceHTTPClient

load_dotenv()

IMG_DIR = "images_modern"
OUT_RFDETR = os.path.join("outputs", "modern_comparison", "rfdetr")
OUT_FURN = os.path.join("outputs", "modern_comparison", "furniture_model")
os.makedirs(OUT_RFDETR, exist_ok=True)
os.makedirs(OUT_FURN, exist_ok=True)

FURNITURE_MODEL_ID = "furniture-detection-biasr/5"
API_KEY = os.environ.get("ROBOFLOW_API_KEY")

box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()


def run_rfdetr(model, path):
    name = os.path.basename(path)
    detections = model.predict(path, threshold=0.4)
    labels = [f"{COCO_CLASSES[c]} {conf:.2f}" for c, conf in zip(detections.class_id, detections.confidence)]
    print(f"\n[RF-DETR] {name}: " + ", ".join(labels) if labels else f"\n[RF-DETR] {name}: (nothing)")
    annotated = detections.metadata["source_image"].copy()
    annotated = box_annotator.annotate(annotated, detections)
    annotated = label_annotator.annotate(annotated, detections, labels)
    Image.fromarray(annotated).save(os.path.join(OUT_RFDETR, name))


def run_furniture_model(client, path):
    name = os.path.basename(path)
    result = client.infer(path, model_id=FURNITURE_MODEL_ID)
    preds = result.get("predictions", [])
    labels_print = [f"{p['class']} {p['confidence']:.2f}" for p in preds]
    print(f"[Furniture model] {name}: " + ", ".join(labels_print) if labels_print else f"[Furniture model] {name}: (nothing)")

    detections = sv.Detections.from_inference(result)
    image = cv2.imread(path)
    labels = [f"{c} {conf:.2f}" for c, conf in zip(detections.data["class_name"], detections.confidence)]
    annotated = box_annotator.annotate(image.copy(), detections)
    annotated = label_annotator.annotate(annotated, detections, labels)
    cv2.imwrite(os.path.join(OUT_FURN, name), annotated)


if __name__ == "__main__":
    print("Loading RF-DETR...")
    rfdetr_model = RFDETRMedium()
    furniture_client = InferenceHTTPClient(api_url="https://detect.roboflow.com", api_key=API_KEY)

    for path in sorted(glob.glob(os.path.join(IMG_DIR, "*.jpg"))):
        run_rfdetr(rfdetr_model, path)
        run_furniture_model(furniture_client, path)

    print(f"\nDone.\nRF-DETR outputs      -> {OUT_RFDETR}\nFurniture model outputs -> {OUT_FURN}")
