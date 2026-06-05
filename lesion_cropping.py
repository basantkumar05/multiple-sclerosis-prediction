# ============================================================
# FIXED LESION CROPPING
# ============================================================

import os
import cv2
import json
from tqdm import tqdm

# ============================================================
# PATHS
# ============================================================

INPUT_PATH = r"C:\Users\basan\Desktop\project_ms\slice\BMRI_Axial_Slices"

MRI_CROP_INFO = r"C:\Users\basan\Desktop\project_ms\slice\BMRI_Cropped_MRI"

OUTPUT_PATH = r"C:\Users\basan\Desktop\project_ms\slice\BMRI_Cropped_Lesion"

os.makedirs(OUTPUT_PATH, exist_ok=True)

# ============================================================
# PROCESS PATIENTS
# ============================================================

for patient in os.listdir(INPUT_PATH):

    patient_path = os.path.join(
        INPUT_PATH,
        patient
    )

    lesion_root = os.path.join(
        patient_path,
        "lesion"
    )

    if not os.path.exists(lesion_root):
        continue

    print("\n" + "=" * 70)
    print(f"PROCESSING: {patient}")
    print("=" * 70)

    # ========================================================
    # PROCESS LESION MODALITIES
    # ========================================================

    for lesion_modality in os.listdir(lesion_root):

        lesion_path = os.path.join(
            lesion_root,
            lesion_modality
        )

        if not os.path.isdir(lesion_path):
            continue

        print(f"\n➡ Processing: {lesion_modality}")

        # ----------------------------------------------------
        # PREFIX
        # ----------------------------------------------------

        prefix = lesion_modality.split("-")[0]

        # ----------------------------------------------------
        # MATCH MRI MODALITY
        # ----------------------------------------------------

        if "Flair" in lesion_modality:

            mri_modality = f"{prefix}-Flair_slice"

        elif "T1" in lesion_modality:

            mri_modality = f"{prefix}-T1_slice"

        elif "T2" in lesion_modality:

            mri_modality = f"{prefix}-T2_slice"

        else:
            continue

        # ----------------------------------------------------
        # JSON PATH
        # ----------------------------------------------------

        json_path = os.path.join(
            MRI_CROP_INFO,
            patient,
            "image",
            mri_modality,
            "crop_coordinates.json"
        )

        if not os.path.exists(json_path):

            print("❌ Missing JSON:")
            print(json_path)

            continue

        # ----------------------------------------------------
        # LOAD JSON
        # ----------------------------------------------------

        with open(json_path, "r") as f:

            crop_info = json.load(f)

        # ----------------------------------------------------
        # OUTPUT FOLDER
        # ----------------------------------------------------

        output_folder = os.path.join(
            OUTPUT_PATH,
            patient,
            "lesion",
            lesion_modality
        )

        os.makedirs(output_folder, exist_ok=True)

        # ----------------------------------------------------
        # IMAGE FILES
        # ----------------------------------------------------

        image_files = sorted([

            f for f in os.listdir(lesion_path)

            if f.lower().endswith(".png")
        ])

        print(f"   Found {len(image_files)} slices")

        # ====================================================
        # PROCESS SLICES
        # ====================================================

        for idx, filename in enumerate(tqdm(image_files)):

            lesion_image_path = os.path.join(
                lesion_path,
                filename
            )

            lesion = cv2.imread(
                lesion_image_path,
                cv2.IMREAD_GRAYSCALE
            )

            if lesion is None:
                continue

            # ------------------------------------------------
            # FIXED FILENAME MATCHING
            # ------------------------------------------------

            if filename in crop_info:

                coord_key = filename

            else:

                # Try nearest match
                coord_key = list(crop_info.keys())[idx]

            # ------------------------------------------------
            # GET COORDINATES
            # ------------------------------------------------

            x = crop_info[coord_key]["x"]
            y = crop_info[coord_key]["y"]
            w = crop_info[coord_key]["w"]
            h = crop_info[coord_key]["h"]

            # ------------------------------------------------
            # APPLY SAME MRI CROP
            # ------------------------------------------------

            cropped_lesion = lesion[
                y:y+h,
                x:x+w
            ]

            # ------------------------------------------------
            # SAVE OUTPUT
            # ------------------------------------------------

            save_path = os.path.join(
                output_folder,
                filename
            )

            success = cv2.imwrite(
                save_path,
                cropped_lesion
            )

            if not success:

                print(f"❌ Failed to save: {save_path}")

            if (idx + 1) % 10 == 0:

                print(f"   Processed {idx + 1} slices")

        print(f"✔ Saved in:")
        print(output_folder)

print("\n" + "=" * 70)
print("✅ LESION CROPPING COMPLETED")
print("=" * 70)