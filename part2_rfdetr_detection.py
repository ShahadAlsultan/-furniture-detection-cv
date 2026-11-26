"""
Part 2 - Object detection with RF-DETR (open-source, runs locally, no API key).

RF-DETR (https://github.com/roboflow/rf-detr) is Roboflow's real-time
DETR-based detector, pretrained on COCO. We use it here instead of a hosted
Roboflow Universe model because it needs no account/API key and the COCO
classes already include furniture: chair, couch, bed, dining table,
potted plant, tv.

This script's real goal is to make the OUTPUT format concrete:
  - a `supervision.Detections` object with:
      .xyxy        -> (N, 4) float array: [x_min, y_min, x_max, y_max] per box, in PIXELS
      .confidence  -> (N,) float array: model's confidence score per box (0-1)
      .class_id    -> (N,) int array: COCO class index per box
      .data["class_name"] -> (N,) str array: human-readable label per box
  - N = number of detections *that survived the confidence threshold*

Run: python part2_rfdetr_detection.py
"""
import os
import glob
import cv2
import numpy as np
import supervision as sv
from PIL import Image
from rfdetr import RFDETRMedium
from rfdetr.assets.coco_classes import COCO_CLASSES

IMG_DIR = "images"
OUT_DIR = os.path.join("outputs", "part2")
os.makedirs(OUT_DIR, exist_ok=True)

# COCO class ids that count as "furniture" for this exercise
FURNITURE_CLASS_NAMES = {"chair", "couch", "bed", "dining table", "potted plant", "tv"}


def explain_detections(detections, image_name):
    print(f"\n=== {image_name}: {len(detections)} detection(s) above threshold ===")
    if len(detections) == 0:
        print("  (nothing passed the confidence threshold)")
        return
    for i in range(len(detections)):
        x1, y1, x2, y2 = detections.xyxy[i]
        conf = detections.confidence[i]
        class_id = detections.class_id[i]
        label = COCO_CLASSES[class_id]
        w, h = x2 - x1, y2 - y1
        print(f"  [{i}] label='{label}' (class_id={class_id})  "
              f"confidence={conf:.3f}  box(xyxy)=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})  "
              f"size={w:.0f}x{h:.0f}px")


def run_on_image(model, image_path, threshold, box_annotator, label_annotator):
    name = os.path.basename(image_path)
    detections = model.predict(image_path, threshold=threshold)
    explain_detections(detections, f"{name} (threshold={threshold})")

    labels = [
        f"{COCO_CLASSES[class_id]} {conf:.2f}"
        for class_id, conf in zip(detections.class_id, detections.confidence)
    ]
    annotated = detections.metadata["source_image"].copy()
    annotated = box_annotator.annotate(annotated, detections)
    annotated = label_annotator.annotate(annotated, detections, labels)

    out_path = os.path.join(OUT_DIR, f"{os.path.splitext(name)[0]}_t{int(threshold*100)}.jpg")
    Image.fromarray(annotated).save(out_path)  # source_image/annotated array is RGB, not BGR
    print(f"  saved annotated image -> {out_path}")
    return detections


def iou(box_a, box_b):
    """Intersection-over-Union between two [x1,y1,x2,y2] boxes."""
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b
    inter_x1, inter_y1 = max(xa1, xb1), max(ya1, yb1)
    inter_x2, inter_y2 = min(xa2, xb2), min(ya2, yb2)
    inter_w, inter_h = max(0, inter_x2 - inter_x1), max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    area_a = (xa2 - xa1) * (ya2 - ya1)
    area_b = (xb2 - xb1) * (yb2 - yb1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


def demo_iou(detections):
    """Show IoU between every pair of boxes in one image: high IoU usually
    means two boxes are describing the same object (what NMS removes)."""
    n = len(detections)
    if n < 2:
        return
    print("\n  Pairwise IoU (how much boxes overlap):")
    for i in range(n):
        for j in range(i + 1, n):
            score = iou(detections.xyxy[i], detections.xyxy[j])
            if score > 0.01:
                print(f"    box {i} vs box {j}: IoU={score:.3f}")


if __name__ == "__main__":
    print("Loading RF-DETR (pretrained on COCO, downloads weights on first run)...")
    model = RFDETRMedium()

    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    image_paths = sorted(glob.glob(os.path.join(IMG_DIR, "*.jpg")))

    # 1) Run each image at a "normal" threshold
    all_detections = {}
    for path in image_paths:
        all_detections[path] = run_on_image(model, path, threshold=0.5,
                                             box_annotator=box_annotator,
                                             label_annotator=label_annotator)

    # 2) Pick one image and sweep the confidence threshold to see the tradeoff
    demo_image = image_paths[0]
    print(f"\n\n--- Confidence threshold sweep on {os.path.basename(demo_image)} ---")
    for t in (0.2, 0.5, 0.7, 0.9):
        run_on_image(model, demo_image, threshold=t,
                     box_annotator=box_annotator, label_annotator=label_annotator)

    # 3) IoU demo on the low-threshold (noisiest) run
    noisy = model.predict(demo_image, threshold=0.2)
    demo_iou(noisy)

    print(f"\nDone. Inspect annotated images in {OUT_DIR}")
