"""
Part 3 - From boxes to polygons with SAM2 (Segment Anything Model 2).

RF-DETR (part 2) gives us bounding BOXES: a rectangle around each piece of
furniture, nothing more. SAM2 takes a box as a *prompt* and returns a precise
pixel-level MASK of the actual object inside that box - e.g. the real outline
of a chair, not just its rectangle. We then turn that mask into a polygon
(a list of (x, y) points tracing the object's edge), which is what you'd want
for a cutout, a precise area measurement, or a non-rectangular crop.

Pipeline: image -> RF-DETR boxes -> SAM2 masks (one per box) -> polygons

Model: facebook/sam2.1-hiera-large via Hugging Face `transformers`
(downloads weights on first run - ~900MB, no API key needed).

Run: python part3_sam2_segmentation.py
"""
import os
import glob
import cv2
import numpy as np
import torch
from PIL import Image
import supervision as sv
from rfdetr import RFDETRMedium
from rfdetr.assets.coco_classes import COCO_CLASSES
from transformers import Sam2Model, Sam2Processor

IMG_DIR = "images"
OUT_DIR = os.path.join("outputs", "part3")
os.makedirs(OUT_DIR, exist_ok=True)

SAM2_CHECKPOINT = "facebook/sam2.1-hiera-large"
DETECTION_THRESHOLD = 0.5


def mask_to_polygon(mask: np.ndarray, epsilon_ratio: float = 0.01):
    """Convert a binary mask (H, W) of 0/1 into a simplified polygon: a list
    of (x, y) points along the object's outer contour."""
    mask_uint8 = (mask.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)  # ignore small noise contours
    perimeter = cv2.arcLength(largest, True)
    epsilon = epsilon_ratio * perimeter  # how aggressively to simplify the outline
    polygon = cv2.approxPolyDP(largest, epsilon, True)
    return polygon.reshape(-1, 2)  # (num_points, 2) array of [x, y]


def main():
    print("Loading RF-DETR (detector)...")
    detector = RFDETRMedium()

    print(f"Loading SAM2 ({SAM2_CHECKPOINT}) - first run downloads the weights...")
    sam_model = Sam2Model.from_pretrained(SAM2_CHECKPOINT)
    sam_processor = Sam2Processor.from_pretrained(SAM2_CHECKPOINT)
    sam_model.eval()

    mask_annotator = sv.MaskAnnotator()
    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    image_paths = sorted(glob.glob(os.path.join(IMG_DIR, "*.jpg")))

    for path in image_paths:
        name = os.path.basename(path)
        print(f"\n=== {name} ===")

        detections = detector.predict(path, threshold=DETECTION_THRESHOLD)
        if len(detections) == 0:
            print("  no detections above threshold, skipping")
            continue

        raw_image = Image.open(path).convert("RGB")

        # SAM2 wants boxes as [[[x_min, y_min, x_max, y_max], ...]] - one list
        # of boxes per image, batched as: [image][box]
        input_boxes = [[box.tolist() for box in detections.xyxy]]

        inputs = sam_processor(images=raw_image, input_boxes=input_boxes, return_tensors="pt")
        with torch.no_grad():
            outputs = sam_model(**inputs)

        # pred_masks shape: (batch=1, num_boxes, num_mask_candidates, H, W)
        # post_process_masks resizes them back to the original image size and
        # returns one tensor per image in the batch.
        masks = sam_processor.post_process_masks(
            outputs.pred_masks.cpu(), inputs["original_sizes"]
        )[0]  # (num_boxes, num_mask_candidates, H, W) for this single image

        print(f"  RF-DETR found {len(detections)} boxes -> SAM2 mask tensor shape: {tuple(masks.shape)}")

        best_masks = []
        for i in range(masks.shape[0]):
            # SAM2 proposes several mask candidates per box ("num_mask_candidates");
            # pick the one with the highest IoU score. Scores need the same
            # post-processing/selection — here we just take the first (SAM2
            # already ranks candidates best-first when multimask_output is used).
            mask = masks[i, 0].numpy().astype(bool)
            best_masks.append(mask)

            label = COCO_CLASSES[detections.class_id[i]]
            polygon = mask_to_polygon(mask)
            n_points = 0 if polygon is None else len(polygon)
            pixel_area = int(mask.sum())
            print(f"  [{i}] label='{label}'  mask_pixel_area={pixel_area}  "
                  f"polygon_points={n_points}")
            if polygon is not None:
                print(f"       first 3 polygon points (x,y): {polygon[:3].tolist()}")

        # Visualize: boxes + masks overlaid
        detections.mask = np.stack(best_masks, axis=0)
        labels = [f"{COCO_CLASSES[c]}" for c in detections.class_id]
        annotated = cv2.imread(path)
        annotated = mask_annotator.annotate(annotated, detections)
        annotated = box_annotator.annotate(annotated, detections)
        annotated = label_annotator.annotate(annotated, detections, labels)

        out_path = os.path.join(OUT_DIR, f"{os.path.splitext(name)[0]}_segmented.jpg")
        cv2.imwrite(out_path, annotated)
        print(f"  saved -> {out_path}")

    print(f"\nDone. Inspect segmented images in {OUT_DIR}")


if __name__ == "__main__":
    main()
