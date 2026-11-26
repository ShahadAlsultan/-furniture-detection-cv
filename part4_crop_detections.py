"""
Part 4 - Crop every detected furniture item out as its own image.

Completes exercise 5: "Crop detected furniture and explore segmentation
masks and polygon-based extraction." Parts 2/3 already did the detection and
the mask/polygon extraction - this part does the actual cropping, two ways:

  1. Box crop: a plain rectangular crop using RF-DETR's xyxy box - fast and
     simple, but includes background inside the rectangle (e.g. a bit of
     floor/wall around a chair).
  2. Mask crop: using SAM2's mask (from part 3) to keep only the pixels that
     belong to the object and make everything else transparent (RGBA) - a
     true cutout, not just a rectangle.

Run: python part4_crop_detections.py
"""
import os
import glob
import numpy as np
import torch
from PIL import Image
from rfdetr import RFDETRMedium
from rfdetr.assets.coco_classes import COCO_CLASSES
from transformers import Sam2Model, Sam2Processor

IMG_DIR = "images"
OUT_BOX = os.path.join("outputs", "part4_crops", "box_crop")
OUT_MASK = os.path.join("outputs", "part4_crops", "mask_cutout")
os.makedirs(OUT_BOX, exist_ok=True)
os.makedirs(OUT_MASK, exist_ok=True)

DETECTION_THRESHOLD = 0.5
SAM2_CHECKPOINT = "facebook/sam2.1-hiera-large"


def box_crop(image: Image.Image, xyxy, pad=10):
    """Rectangular crop straight from the detection box, with a small pad
    so we don't cut right at the object's edge."""
    x1, y1, x2, y2 = xyxy
    w, h = image.size
    x1 = max(0, int(x1) - pad)
    y1 = max(0, int(y1) - pad)
    x2 = min(w, int(x2) + pad)
    y2 = min(h, int(y2) + pad)
    return image.crop((x1, y1, x2, y2))


def mask_cutout(image: Image.Image, mask: np.ndarray, xyxy, pad=10):
    """True cutout: keep only the masked pixels (alpha channel), cropped
    down to the object's bounding box so the saved file isn't full-image
    size."""
    rgba = image.convert("RGBA")
    arr = np.array(rgba)
    arr[~mask, 3] = 0  # make everything outside the mask transparent
    cutout = Image.fromarray(arr)
    return box_crop(cutout, xyxy, pad=pad)


def main():
    print("Loading RF-DETR (detector)...")
    detector = RFDETRMedium()
    print(f"Loading SAM2 ({SAM2_CHECKPOINT})...")
    sam_model = Sam2Model.from_pretrained(SAM2_CHECKPOINT)
    sam_processor = Sam2Processor.from_pretrained(SAM2_CHECKPOINT)
    sam_model.eval()

    for path in sorted(glob.glob(os.path.join(IMG_DIR, "*.jpg"))):
        name = os.path.splitext(os.path.basename(path))[0]
        detections = detector.predict(path, threshold=DETECTION_THRESHOLD)
        if len(detections) == 0:
            continue

        raw_image = Image.open(path).convert("RGB")
        input_boxes = [[box.tolist() for box in detections.xyxy]]
        inputs = sam_processor(images=raw_image, input_boxes=input_boxes, return_tensors="pt")
        with torch.no_grad():
            outputs = sam_model(**inputs)
        masks = sam_processor.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"])[0]

        print(f"\n=== {name} ===")
        for i in range(len(detections)):
            label = COCO_CLASSES[detections.class_id[i]]
            conf = detections.confidence[i]
            xyxy = detections.xyxy[i]
            mask = masks[i, 0].numpy().astype(bool)

            crop1 = box_crop(raw_image, xyxy)
            crop2 = mask_cutout(raw_image, mask, xyxy)

            fname = f"{name}_{i}_{label}_{conf:.2f}.png"
            crop1.save(os.path.join(OUT_BOX, fname))
            crop2.save(os.path.join(OUT_MASK, fname))
            print(f"  [{i}] {label} ({conf:.2f}) -> box crop {crop1.size}, mask cutout {crop2.size}")

    print(f"\nDone.\nBox crops   -> {OUT_BOX}\nMask cutouts -> {OUT_MASK}")


if __name__ == "__main__":
    main()
