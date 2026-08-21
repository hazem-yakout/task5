import cv2
import numpy as np
import os
import glob


# ==========================================
# Settings
# ==========================================

INPUT_FOLDER = "images"
OUTPUT_FOLDER = "labels"

MIN_AREA = 150

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# ==========================================
# Create masks
# ==========================================

def get_masks(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # --------------------------------------
    # Blue
    # class_id = 0
    # --------------------------------------
    blue_mask = cv2.inRange(
        hsv,
        np.array([90, 60, 40]),
        np.array([140, 255, 255])
    )

    # --------------------------------------
    # Red
    # class_id = 1
    # --------------------------------------
    red1 = cv2.inRange(
        hsv,
        np.array([0, 60, 40]),
        np.array([10, 255, 255])
    )

    red2 = cv2.inRange(
        hsv,
        np.array([170, 60, 40]),
        np.array([180, 255, 255])
    )

    red_mask = cv2.bitwise_or(red1, red2)

    return blue_mask, red_mask


# ==========================================
# Clean mask
# ==========================================

def clean_mask(mask):

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (5, 5)
    )

    # Remove small noise
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    # Fill small holes
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    return mask


# ==========================================
# Detect objects
# ==========================================

def detect_objects(mask, class_id, image_width, image_height):

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    objects = []

    for contour in contours:

        area = cv2.contourArea(contour)

        # Remove small noise
        if area < MIN_AREA:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        if w < 10 or h < 10:
            continue

        # ----------------------------------
        # Check if the object is approximately
        # circular
        # ----------------------------------

        perimeter = cv2.arcLength(
            contour,
            True
        )

        if perimeter == 0:
            continue

        circularity = (
            4 * np.pi * area
        ) / (perimeter * perimeter)

        # Balls should be reasonably circular
        if circularity < 0.45:
            continue

        # ----------------------------------
        # Center
        # ----------------------------------

        x_center = x + w / 2
        y_center = y + h / 2

        # ----------------------------------
        # Normalize coordinates
        # ----------------------------------

        x_center /= image_width
        y_center /= image_height
        w_normalized = w / image_width
        h_normalized = h / image_height

        objects.append(
            (
                class_id,
                x_center,
                y_center,
                w_normalized,
                h_normalized
            )
        )

    return objects


# ==========================================
# Process one image
# ==========================================

def process_image(image_path):

    image = cv2.imread(image_path)

    if image is None:
        print("Could not read:", image_path)
        return

    height, width = image.shape[:2]

    # Get color masks
    blue_mask, red_mask = get_masks(image)

    # Remove noise
    blue_mask = clean_mask(blue_mask)
    red_mask = clean_mask(red_mask)

    # --------------------------------------
    # Detect blue balls
    # class 0
    # --------------------------------------

    blue_objects = detect_objects(
        blue_mask,
        0,
        width,
        height
    )

    # --------------------------------------
    # Detect red balls
    # class 1
    # --------------------------------------

    red_objects = detect_objects(
        red_mask,
        1,
        width,
        height
    )

    # Combine detections
    objects = blue_objects + red_objects

    # --------------------------------------
    # Output filename
    # --------------------------------------

    filename = os.path.splitext(
        os.path.basename(image_path)
    )[0]

    output_file = os.path.join(
        OUTPUT_FOLDER,
        filename + ".txt"
    )

    # --------------------------------------
    # Write labels
    # --------------------------------------

    with open(output_file, "w") as f:

        for obj in objects:

            class_id, xc, yc, w, h = obj

            f.write(
                f"{class_id} "
                f"{xc:.6f} "
                f"{yc:.6f} "
                f"{w:.6f} "
                f"{h:.6f}\n"
            )

    print(
        f"{filename}: "
        f"{len(objects)} objects detected"
    )


# ==========================================
# Main
# ==========================================

def main():

    extensions = [
        "*.jpg",
        "*.jpeg",
        "*.png",
        "*.bmp"
    ]

    image_files = []

    for extension in extensions:
        image_files.extend(
            glob.glob(
                os.path.join(
                    INPUT_FOLDER,
                    extension
                )
            )
        )

    print(
        f"Found {len(image_files)} images."
    )

    for image_path in image_files:
        process_image(image_path)

    print("\nDone!")
    print(
        f"Labels saved in: {OUTPUT_FOLDER}"
    )


if __name__ == "__main__":
    main()