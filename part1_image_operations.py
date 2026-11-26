"""
Part 1 - Basic image operations with different Computer Vision approaches.

Same operations (inspect, resize, crop, rotate, blur, grayscale, edges, color
space) done three ways so you can see how the libraries differ:
  - Pillow (PIL)   -> simple, object-oriented, great for everyday image I/O
  - OpenCV (cv2)   -> fast, array-based (BGR by default!), the CV workhorse
  - NumPy           -> raw pixel-array manipulation, no "image" abstraction

Run: python part1_image_operations.py
Outputs are written to outputs/part1/
"""
import os
import numpy as np
from PIL import Image, ImageFilter
import cv2

IMG_DIR = "images"
OUT_DIR = os.path.join("outputs", "part1")
os.makedirs(OUT_DIR, exist_ok=True)

SAMPLE = os.path.join(IMG_DIR, "living_room.jpg")


def inspect_image(path):
    """Look at an image from all three angles: PIL, OpenCV, NumPy."""
    print(f"\n--- Inspecting {path} ---")

    # PIL: gives you high-level metadata (format, mode, size) immediately
    pil_img = Image.open(path)
    print(f"PIL   -> format={pil_img.format}, mode={pil_img.mode}, "
          f"size(w,h)={pil_img.size}")

    # OpenCV: reads straight into a NumPy array, BGR channel order, no metadata
    cv_img = cv2.imread(path)  # shape = (height, width, channels)
    print(f"OpenCV-> shape(h,w,c)={cv_img.shape}, dtype={cv_img.dtype}, "
          f"channel order=BGR")

    # NumPy: once you have pixels in an array, that *is* the image
    arr = np.array(pil_img)
    print(f"NumPy -> shape={arr.shape}, dtype={arr.dtype}, "
          f"min={arr.min()}, max={arr.max()}, mean={arr.mean():.1f}")

    return pil_img, cv_img, arr


def resize_crop_rotate(path):
    pil_img = Image.open(path).convert("RGB")
    cv_img = cv2.imread(path)

    # --- Resize ---
    pil_resized = pil_img.resize((400, 300))                      # PIL: target size directly
    cv_resized = cv2.resize(cv_img, (400, 300), interpolation=cv2.INTER_AREA)  # OpenCV: needs an interpolation mode
    pil_resized.save(os.path.join(OUT_DIR, "resize_pil.jpg"))
    cv2.imwrite(os.path.join(OUT_DIR, "resize_opencv.jpg"), cv_resized)

    # --- Crop (box = left, top, right, bottom for PIL; slicing for OpenCV/NumPy) ---
    w, h = pil_img.size
    box = (w // 4, h // 4, 3 * w // 4, 3 * h // 4)  # centered crop
    pil_cropped = pil_img.crop(box)
    cv_cropped = cv_img[box[1]:box[3], box[0]:box[2]]  # NumPy slicing is [rows, cols] = [y, x]
    pil_cropped.save(os.path.join(OUT_DIR, "crop_pil.jpg"))
    cv2.imwrite(os.path.join(OUT_DIR, "crop_opencv.jpg"), cv_cropped)

    # --- Rotate ---
    pil_rotated = pil_img.rotate(30, expand=True)  # PIL: rotates around center, can grow canvas
    (cx, cy) = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D((cx, cy), 30, 1.0)  # OpenCV: needs an explicit affine matrix
    cv_rotated = cv2.warpAffine(cv_img, M, (w, h))
    pil_rotated.save(os.path.join(OUT_DIR, "rotate_pil.jpg"))
    cv2.imwrite(os.path.join(OUT_DIR, "rotate_opencv.jpg"), cv_rotated)

    print("Saved resize/crop/rotate outputs to", OUT_DIR)


def blur_and_filters(path):
    pil_img = Image.open(path).convert("RGB")
    cv_img = cv2.imread(path)

    # Blur
    pil_blur = pil_img.filter(ImageFilter.GaussianBlur(radius=6))
    cv_blur = cv2.GaussianBlur(cv_img, (0, 0), sigmaX=6)
    pil_blur.save(os.path.join(OUT_DIR, "blur_pil.jpg"))
    cv2.imwrite(os.path.join(OUT_DIR, "blur_opencv.jpg"), cv_blur)

    # Grayscale (color space reduction)
    pil_gray = pil_img.convert("L")
    cv_gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    pil_gray.save(os.path.join(OUT_DIR, "gray_pil.jpg"))
    cv2.imwrite(os.path.join(OUT_DIR, "gray_opencv.jpg"), cv_gray)

    # Edge detection (OpenCV's Canny; no PIL equivalent built in, so we use
    # PIL's FIND_EDGES filter as the closest "PIL-only" comparison)
    pil_edges = pil_img.convert("L").filter(ImageFilter.FIND_EDGES)
    cv_edges = cv2.Canny(cv_gray, threshold1=100, threshold2=200)
    pil_edges.save(os.path.join(OUT_DIR, "edges_pil.jpg"))
    cv2.imwrite(os.path.join(OUT_DIR, "edges_opencv_canny.jpg"), cv_edges)

    # Color space conversion: RGB -> HSV (useful for color-based thresholding)
    cv_hsv = cv2.cvtColor(cv_img, cv2.COLOR_BGR2HSV)
    cv2.imwrite(os.path.join(OUT_DIR, "hsv_opencv.jpg"), cv_hsv)  # saved as-is just to inspect channel values

    print("Saved blur/grayscale/edges/HSV outputs to", OUT_DIR)


def numpy_only_ops(path):
    """Operations done with *only* NumPy, no PIL/OpenCV calls, to show what's
    actually happening to the pixel array underneath both libraries."""
    arr = np.array(Image.open(path).convert("RGB"))  # (H, W, 3) uint8

    # Horizontal flip = reverse the column axis
    flipped = arr[:, ::-1, :]

    # Manual grayscale via the luminosity formula (same weights OpenCV/PIL use)
    gray = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]).astype(np.uint8)

    # Brightness adjustment: add to every pixel, clip to valid 0-255 range
    brighter = np.clip(arr.astype(np.int16) + 40, 0, 255).astype(np.uint8)

    Image.fromarray(flipped).save(os.path.join(OUT_DIR, "flip_numpy.jpg"))
    Image.fromarray(gray).save(os.path.join(OUT_DIR, "gray_numpy.jpg"))
    Image.fromarray(brighter).save(os.path.join(OUT_DIR, "bright_numpy.jpg"))

    print("Saved flip/gray/brightness (pure NumPy) outputs to", OUT_DIR)


if __name__ == "__main__":
    inspect_image(SAMPLE)
    resize_crop_rotate(SAMPLE)
    blur_and_filters(SAMPLE)
    numpy_only_ops(SAMPLE)
    print(f"\nDone. Compare the *_pil.jpg vs *_opencv.jpg vs *_numpy.jpg files in {OUT_DIR}")
