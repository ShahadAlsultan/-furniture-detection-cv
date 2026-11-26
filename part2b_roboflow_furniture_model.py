"""
Part 2b - Same idea as part2_rfdetr_detection.py, but using a model that is
actually trained ONLY on furniture, hosted on Roboflow Universe:

  Project: hercules-workspace/furniture-detection-biasr
  Type:    object-detection
  Classes: 37 fine-grained furniture types (Standard-Chair, Armchair,
           Office-Chair, Standard-Sofa, Big-Bed, Twin-Bed, Side-Table,
           Bar-Table, TV-Stand, Bookshelf ("Shelve-Storage"), etc.)

Unlike RF-DETR (part 2), which is a *general* COCO detector that happens to
include a few furniture classes (chair/couch/bed/dining table), this model
was trained specifically to tell furniture *sub-types* apart.

Needs a Roboflow account + API key (unlike RF-DETR). Put the key in a local
.env file as:
    ROBOFLOW_API_KEY=your_key_here
(.env is never read by anything except this script - keep it out of git.)

Run: python part2b_roboflow_furniture_model.py
"""
import os
import glob
from dotenv import load_dotenv
import cv2
import supervision as sv
from inference_sdk import InferenceHTTPClient

load_dotenv()

IMG_DIR = "images"
OUT_DIR = os.path.join("outputs", "part2b")
os.makedirs(OUT_DIR, exist_ok=True)

MODEL_ID = "furniture-detection-biasr/5"  # <project-slug>/<version>
API_KEY = os.environ.get("ROBOFLOW_API_KEY")


def explain(result, image_name):
    preds = result.get("predictions", [])
    print(f"\n=== {image_name}: {len(preds)} detection(s) ===")
    for p in preds:
        # Roboflow's hosted API returns boxes as CENTER x/y + width/height,
        # not corner coordinates like RF-DETR's xyxy - a different convention
        # to watch out for when you switch models/providers.
        cx, cy, w, h = p["x"], p["y"], p["width"], p["height"]
        x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        print(f"  class='{p['class']}'  confidence={p['confidence']:.3f}  "
              f"center=({cx:.0f},{cy:.0f}) size={w:.0f}x{h:.0f}  "
              f"xyxy=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})")


def main():
    if not API_KEY:
        raise SystemExit("Set ROBOFLOW_API_KEY in a .env file first.")

    client = InferenceHTTPClient(api_url="https://detect.roboflow.com", api_key=API_KEY)

    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    for path in sorted(glob.glob(os.path.join(IMG_DIR, "*.jpg"))):
        name = os.path.basename(path)
        result = client.infer(path, model_id=MODEL_ID)
        explain(result, name)

        detections = sv.Detections.from_inference(result)
        image = cv2.imread(path)
        labels = [
            f"{cls} {conf:.2f}"
            for cls, conf in zip(detections.data["class_name"], detections.confidence)
        ]
        annotated = box_annotator.annotate(image.copy(), detections)
        annotated = label_annotator.annotate(annotated, detections, labels)

        out_path = os.path.join(OUT_DIR, f"{os.path.splitext(name)[0]}_furniture.jpg")
        cv2.imwrite(out_path, annotated)
        print(f"  saved -> {out_path}")

    print(f"\nDone. Compare these against outputs/part2 (RF-DETR/COCO) for the same images.")


if __name__ == "__main__":
    main()
