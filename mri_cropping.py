# ============================================================
# STEP 1:
# COMPUTE CROPPING FROM MRI IMAGES
# SAVE CROPPED MRI + CROP COORDINATES
# ============================================================

import os
import cv2
import json
import numpy as np
from tqdm import tqdm

# ============================================================
# INPUT MRI FOLDER
# ============================================================

INPUT_PATH = r"C:\Users\basan\Desktop\project_ms\slice\BMRI_Skull_Stripped"

# ============================================================
# OUTPUT MRI FOLDER
# ============================================================

OUTPUT_PATH = r"C:\Users\basan\Desktop\project_ms\slice\BMRI_Cropped_MRI"

os.makedirs(OUTPUT_PATH, exist_ok=True)

# ============================================================
# GET CROP COORDINATES
# ============================================================

def get_crop_coordinates(image):

    _, thresh = cv2.threshold(
        image,
        10,
        255,
        cv2.THRESH_BINARY
    )

    coords = cv2.findNonZero(thresh)

    if coords is None:
        return 0, 0, image.shape[1], image.shape[0]

    x, y, w, h = cv2.boundingRect(coords)

    padding = 5

    x = max(x - padding, 0)
    y = max(y - padding, 0)

    w = min(w + 2 * padding, image.shape[1] - x)
    h = min(h + 2 * padding, image.shape[0] - y)

    return x, y, w, h

# ============================================================
# PROCESS ALL PATIENTS
# ============================================================

for patient in os.listdir(INPUT_PATH):

    patient_path = os.path.join(INPUT_PATH, patient)

    image_root = os.path.join(patient_path, "image")

    if not os.path.exists(image_root):
        continue

    for modality in os.listdir(image_root):

        modality_path = os.path.join(
            image_root,
            modality
        )

        if not os.path.isdir(modality_path):
            continue

        print(f"\nProcessing: {patient} -> {modality}")

        output_folder = os.path.join(
            OUTPUT_PATH,
            patient,
            "image",
            modality
        )

        os.makedirs(output_folder, exist_ok=True)

        crop_info = {}

        image_files = sorted([
            f for f in os.listdir(modality_path)
            if f.endswith(".png")
        ])

        for filename in tqdm(image_files):

            image_path = os.path.join(
                modality_path,
                filename
            )

            image = cv2.imread(
                image_path,
                cv2.IMREAD_GRAYSCALE
            )

            if image is None:
                continue

            # ------------------------------------------------
            # GET CROP COORDINATES
            # ------------------------------------------------

            x, y, w, h = get_crop_coordinates(image)

            crop_info[filename] = {
                "x": int(x),
                "y": int(y),
                "w": int(w),
                "h": int(h)
            }

            # ------------------------------------------------
            # APPLY CROP
            # ------------------------------------------------

            cropped = image[y:y+h, x:x+w]

            save_path = os.path.join(
                output_folder,
                filename
            )

            cv2.imwrite(save_path, cropped)

        # ----------------------------------------------------
        # SAVE CROP COORDINATES
        # ----------------------------------------------------

        json_path = os.path.join(
            output_folder,
            "crop_coordinates.json"
        )

        with open(json_path, "w") as f:
            json.dump(crop_info, f, indent=4)

print("\n✅ MRI CROPPING COMPLETED")