# Furniture Detection CV

A computer vision pipeline that detects furniture in photos, segments it at the
pixel level, and extracts clean cutouts of each item - comparing a
general-purpose object detector against a model trained specifically on
furniture.

## What it does

1. **Image processing** - loads, inspects, resizes, crops, rotates, blurs, and
   edge-detects images using Pillow, OpenCV, and NumPy.
2. **Object detection** - runs two different detectors on the same photos:
   - [RF-DETR](https://github.com/roboflow/rf-detr): a general, COCO-pretrained
     detector that recognizes furniture among 80 everyday object classes.
   - A furniture-specific model from
     [Roboflow Universe](https://universe.roboflow.com/hercules-workspace/furniture-detection-biasr),
     trained on 37 fine-grained furniture types (`Standard-Chair`, `Armchair`,
     `Standard-Sofa`, `Big-Bed`, `Side-Table`, ...).
3. **Segmentation** - feeds each detected bounding box into
   [SAM2](https://huggingface.co/docs/transformers/en/model_doc/sam2) to get a
   pixel-precise mask of the object, then simplifies that mask into a polygon.
4. **Extraction** - crops every detected item out as its own image, both as a
   plain rectangle and as a transparent-background cutout using the SAM2 mask.

## Why two detectors

A general model (RF-DETR) is flexible but only knows a handful of generic
furniture categories (`chair`, `couch`, `bed`, `dining table`). A model
fine-tuned specifically for furniture gives far more precise labels
(`Office-Chair` vs `Standard-Chair` vs `Armchair`) on furniture that looks
like its training data, but is more brittle on anything unusual (off-angle
shots, close-ups, antique furniture). Running both side by side on the same
photos makes that tradeoff concrete - see [Results](#results).

## Project structure

```
images/                   sample photos: dining room, living room, bedroom, couch
images_modern/            a second, more modern furniture photo set
part1_image_operations.py   resize / crop / rotate / blur / edges / color space
part2_rfdetr_detection.py   general detector + confidence threshold + IoU
part2b_roboflow_furniture_model.py   furniture-specific detector
part3_sam2_segmentation.py  box -> mask -> polygon
part4_crop_detections.py    box crop vs mask cutout
compare_modern_furniture.py both detectors, side by side, on images_modern/
outputs/                  every script's generated images
```

## Setup

```
pip install -r requirements.txt
```

RF-DETR and SAM2 are open-weight models that run locally - no account needed;
they just download their weights once on first run.

`part2b_roboflow_furniture_model.py` and `compare_modern_furniture.py` call a
**hosted** Roboflow model instead, so they need an API key:

```
cp .env.example .env
# edit .env and set ROBOFLOW_API_KEY=<your key, from app.roboflow.com -> Settings -> API Keys>
```

## Usage

```
python part1_image_operations.py
python part2_rfdetr_detection.py
python part2b_roboflow_furniture_model.py
python part3_sam2_segmentation.py
python part4_crop_detections.py
python compare_modern_furniture.py
```

Each script writes its results to `outputs/<script_name>/`.

## Results

**General detector vs furniture-specific model, same photo:**

| RF-DETR (general, COCO classes) | Furniture-only model (37 classes) |
|---|---|
| ![RF-DETR dining room](outputs/part2/dining_room_t50.jpg) | ![Furniture model dining room](outputs/part2b/dining_room_furniture.jpg) |

RF-DETR finds a generic `chair` / `dining table` / `refrigerator`; the
furniture-only model names the exact sub-type (`Standard-Chair`,
`Standard-Table`) and ignores the fridge, which isn't a furniture class it
knows.

**Box detection vs pixel-precise segmentation:**

![SAM2 segmented dining room](outputs/part3/dining_room_segmented.jpg)

Each chair and table outline follows the real object shape instead of a
rectangle - that's what makes polygon extraction possible.

**Box crop vs mask cutout, same chair:**

| Box crop (includes background) | Mask cutout (transparent background) |
|---|---|
| ![box crop chair](outputs/part4_crops/box_crop/bedroom_0_chair_0.94.png) | ![mask cutout chair](outputs/part4_crops/mask_cutout/bedroom_0_chair_0.94.png) |

**Same comparison on a second, more modern furniture set:**

| RF-DETR (general) | Furniture-only model |
|---|---|
| ![RF-DETR modern living room](outputs/modern_comparison/rfdetr/modern_living_room.jpg) | ![Furniture model modern living room](outputs/modern_comparison/furniture_model/modern_living_room.jpg) |

The furniture-only model is noticeably cleaner on a typical furniture shot,
but on an unusual close-up (an upholstered headboard, not shown above) it
mislabels the object entirely, while the general model's broader training
still produces a reasonable (if lower-confidence) guess. Neither model is
strictly better - they fail in different places.

**Pillow vs OpenCV, same edge-detection step:**

| Pillow (`FIND_EDGES`) | OpenCV (`Canny`) |
|---|---|
| ![PIL edges](outputs/part1/edges_pil.jpg) | ![OpenCV edges](outputs/part1/edges_opencv_canny.jpg) |

## Other detectors worth knowing

- **YOLO** (Ultralytics) - the other dominant real-time detector, same kind of
  box/confidence/class output as RF-DETR, but a single-stage CNN architecture
  instead of a transformer/DETR.
- **Roboflow Universe** - a public catalog of thousands of fine-tuned models;
  `part2b` and `compare_modern_furniture.py` show the pattern for swapping in
  any other model ID from there.
