# ============================================================
# RESIZE / SCALE CROPPED MRI IMAGES
# SAME OUTPUT SIZE FOR ALL MRI SLICES
# ============================================================

import os
import cv2
from tqdm import tqdm

# ============================================================
# INPUT MRI FOLDER
# ============================================================

INPUT_PATH = r"C:\Users\basan\Desktop\project_ms\preprocessed_data\BMRI_Cropped_MRI"

# ============================================================
# OUTPUT MRI FOLDER
# ============================================================

OUTPUT_PATH = r"C:\Users\basan\Desktop\project_ms\preprocessed_data\BMRI_Resized_MRI"

os.makedirs(OUTPUT_PATH, exist_ok=True)

# ============================================================
# TARGET SIZE
# ============================================================

TARGET_SIZE = (256, 256)

# ============================================================
# PROCESS ALL PATIENTS
# ============================================================

for patient in os.listdir(INPUT_PATH):

    patient_path = os.path.join(INPUT_PATH, patient)

    image_root = os.path.join(patient_path, "image")

    if not os.path.exists(image_root):
        continue

    print("\n" + "=" * 70)
    print(f"PROCESSING: {patient}")
    print("=" * 70)

    # ========================================================
    # PROCESS MODALITIES
    # ========================================================

    for modality in os.listdir(image_root):

        modality_path = os.path.join(
            image_root,
            modality
        )

        if not os.path.isdir(modality_path):
            continue

        print(f"\n➡ Processing: {modality}")

        # ----------------------------------------------------
        # OUTPUT FOLDER
        # ----------------------------------------------------

        output_folder = os.path.join(
            OUTPUT_PATH,
            patient,
            "image",
            modality
        )

        os.makedirs(output_folder, exist_ok=True)

        # ----------------------------------------------------
        # IMAGE FILES
        # ----------------------------------------------------

        image_files = sorted([

            f for f in os.listdir(modality_path)

            if f.lower().endswith(".png")
        ])

        # ====================================================
        # PROCESS EACH IMAGE
        # ====================================================

        for idx, filename in enumerate(tqdm(image_files)):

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
            # RESIZE IMAGE
            # ------------------------------------------------

            resized = cv2.resize(
                image,
                TARGET_SIZE,
                interpolation=cv2.INTER_LINEAR
            )

            # ------------------------------------------------
            # SAVE OUTPUT
            # ------------------------------------------------

            save_path = os.path.join(
                output_folder,
                filename
            )

            cv2.imwrite(save_path, resized)

        print(f"✔ Saved in:")
        print(output_folder)

print("\n" + "=" * 70)
print("✅ MRI RESIZING COMPLETED")
print("=" * 70)