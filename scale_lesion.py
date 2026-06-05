# ============================================================
# RESIZE / SCALE LESION MASKS
# SAME OUTPUT SIZE AS MRI
# ============================================================

import os
import cv2
from tqdm import tqdm

# ============================================================
# INPUT LESION FOLDER
# ============================================================

INPUT_PATH = r"C:\Users\basan\Desktop\project_ms\preprocessed_data\BMRI_Cropped_Lesion"

# ============================================================
# OUTPUT LESION FOLDER
# ============================================================

OUTPUT_PATH = r"C:\Users\basan\Desktop\project_ms\preprocessed_data\BMRI_Resized_Lesion"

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

    lesion_root = os.path.join(patient_path, "lesion")

    if not os.path.exists(lesion_root):
        continue

    print("\n" + "=" * 70)
    print(f"PROCESSING: {patient}")
    print("=" * 70)

    # ========================================================
    # PROCESS LESION MODALITIES
    # ========================================================

    for modality in os.listdir(lesion_root):

        modality_path = os.path.join(
            lesion_root,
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
            "lesion",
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
        # PROCESS EACH MASK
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
            # RESIZE MASK
            # IMPORTANT:
            # USE NEAREST INTERPOLATION FOR MASKS
            # ------------------------------------------------

            resized = cv2.resize(
                image,
                TARGET_SIZE,
                interpolation=cv2.INTER_NEAREST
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
print("✅ LESION RESIZING COMPLETED")
print("=" * 70)